"""Fused Triton forward and backward kernels for ChessRayMix (8-ray occlusion scan + knight gather)."""
import math
import torch

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
    TRITON_AVAILABLE = True
except Exception:
    TRITON_AVAILABLE = False

RAY_BLOCK_R = 16
DIRS_8 = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
KNIGHT_DELTAS = ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1))


def build_ray_and_knight_tables(board_h: int = 8, board_w: int = 10) -> dict:
    """Precomputes CPU geometry tables for maximal rays and 1-hop knight adjacency."""
    n_sq = board_h * board_w
    max_len = max(board_h, board_w)
    rays = []
    for d, (dr, df) in enumerate(DIRS_8):
        for sq in range(n_sq):
            r, c = divmod(sq, board_w)
            pr, pc = r - dr, c - df
            if 0 <= pr < board_h and 0 <= pc < board_w:
                continue
            seq = []
            cr, cc = r, c
            while 0 <= cr < board_h and 0 <= cc < board_w:
                seq.append(cr * board_w + cc)
                cr += dr
                cc += df
            rays.append((len(seq), d, seq))

    # Sort descending by length so every RAY_BLOCK_R group shares similar iteration depth.
    rays.sort(key=lambda item: -item[0])
    n_rays = len(rays)

    ray_dir = torch.empty(n_rays, dtype=torch.int32)
    ray_sq_rev = torch.full((n_rays, max_len), -1, dtype=torch.int32)
    ray_sq_fwd = torch.full((n_rays, max_len), -1, dtype=torch.int32)
    for i, (length, d, seq) in enumerate(rays):
        ray_dir[i] = d
        for t in range(length):
            ray_sq_fwd[i, t] = seq[t]
            ray_sq_rev[i, t] = seq[length - 1 - t]

    n_blocks = math.ceil(n_rays / RAY_BLOCK_R)
    ray_block_lens = torch.empty(n_blocks, dtype=torch.int32)
    for b in range(n_blocks):
        ray_block_lens[b] = rays[b * RAY_BLOCK_R][0]

    kn_nbrs = torch.full((n_sq, 8), -1, dtype=torch.int32)
    kn_deg = [0] * n_sq
    for sq in range(n_sq):
        r, c = divmod(sq, board_w)
        k = 0
        for dr, df in KNIGHT_DELTAS:
            nr, nc = r + dr, c + df
            if 0 <= nr < board_h and 0 <= nc < board_w:
                kn_nbrs[sq, k] = nr * board_w + nc
                k += 1
        kn_deg[sq] = k

    kn_inv_deg = torch.tensor(
        [1.0 / d if d > 0 else 0.0 for d in kn_deg], dtype=torch.float32
    )
    # Row-normalized knight_adj is asymmetric, so transpose uses neighbor degrees.
    kn_bwd_w = torch.zeros((n_sq, 8), dtype=torch.float32)
    for sq in range(n_sq):
        for k in range(8):
            nsq = int(kn_nbrs[sq, k].item())
            if nsq >= 0 and kn_deg[nsq] > 0:
                kn_bwd_w[sq, k] = 1.0 / kn_deg[nsq]

    return {
        "ray_dir": ray_dir,
        "ray_sq_rev": ray_sq_rev,
        "ray_sq_fwd": ray_sq_fwd,
        "ray_block_lens": ray_block_lens,
        "kn_nbrs": kn_nbrs,
        "kn_inv_deg": kn_inv_deg,
        "kn_bwd_w": kn_bwd_w,
    }


if TRITON_AVAILABLE:
    @triton.jit
    def _ray_scan_mix_fwd_kernel(
        v_ptr, g_ptr, kn_ptr, out_ptr,
        ray_dir_ptr, ray_sq_rev_ptr, block_lens_ptr,
        kn_nbrs_ptr, kn_inv_deg_ptr,
        stride_vb, stride_vsq,
        stride_gb, stride_gsq,
        stride_kb, stride_ksq,
        stride_ob, stride_osq,
        n_rays, n_sq, c_dir, c_kn,
        max_len: tl.constexpr,
        n_ray_blocks: tl.constexpr,
        n_kn_c_blocks: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_SQ: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_y = tl.program_id(1)

        if pid_y < n_ray_blocks:
            r_offs = pid_y * BLOCK_R + tl.arange(0, BLOCK_R)
            r_mask = r_offs < n_rays
            c_offs = tl.arange(0, BLOCK_C)
            c_mask = c_offs < c_dir
            d = tl.load(ray_dir_ptr + r_offs, mask=r_mask, other=0)
            blen = tl.load(block_lens_ptr + pid_y)
            state = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)

            v_base = v_ptr + b * stride_vb
            g_base = g_ptr + b * stride_gb
            o_base = out_ptr + b * stride_ob
            d_c = d * c_dir

            for t in range(blen):
                sq = tl.load(ray_sq_rev_ptr + r_offs * max_len + t, mask=r_mask, other=-1)
                valid = r_mask & (sq >= 0)
                safe_sq = tl.where(valid, sq, 0)
                vc_mask = valid[:, None] & c_mask[None, :]

                o_ptrs = o_base + safe_sq[:, None] * stride_osq + d_c[:, None] + c_offs[None, :]
                tl.store(o_ptrs, state.to(out_ptr.dtype.element_ty), mask=vc_mask)

                v_ptrs = v_base + safe_sq[:, None] * stride_vsq + d_c[:, None] + c_offs[None, :]
                v_val = tl.load(v_ptrs, mask=vc_mask, other=0.0).to(tl.float32)
                g_ptrs = g_base + safe_sq * stride_gsq + d
                g_log = tl.load(g_ptrs, mask=valid, other=0.0).to(tl.float32)
                g_val = tl.sigmoid(g_log)
                state = tl.where(valid[:, None], v_val + g_val[:, None] * state, state)
        else:
            kn_pid = pid_y - n_ray_blocks
            sq_blk = kn_pid // n_kn_c_blocks
            k_blk = kn_pid % n_kn_c_blocks
            sq_offs = sq_blk * BLOCK_SQ + tl.arange(0, BLOCK_SQ)
            sq_mask = sq_offs < n_sq
            k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = k_offs < c_kn

            acc = tl.zeros((BLOCK_SQ, BLOCK_K), dtype=tl.float32)
            kn_base = kn_ptr + b * stride_kb
            for k in tl.static_range(8):
                nsq = tl.load(kn_nbrs_ptr + sq_offs * 8 + k, mask=sq_mask, other=-1)
                valid = sq_mask & (nsq >= 0)
                safe_nsq = tl.where(valid, nsq, 0)
                ptrs = kn_base + safe_nsq[:, None] * stride_ksq + k_offs[None, :]
                acc += tl.load(ptrs, mask=valid[:, None] & k_mask[None, :], other=0.0).to(tl.float32)

            inv_deg = tl.load(kn_inv_deg_ptr + sq_offs, mask=sq_mask, other=0.0)
            acc = acc * inv_deg[:, None]
            o_ptrs = out_ptr + b * stride_ob + sq_offs[:, None] * stride_osq + 8 * c_dir + k_offs[None, :]
            tl.store(o_ptrs, acc.to(out_ptr.dtype.element_ty), mask=sq_mask[:, None] & k_mask[None, :])

    @triton.jit
    def _ray_scan_mix_bwd_kernel(
        dout_ptr, g_ptr, out_ptr,
        dv_ptr, dg_ptr, dkn_ptr,
        ray_dir_ptr, ray_sq_fwd_ptr, block_lens_ptr,
        kn_nbrs_ptr, kn_bwd_w_ptr,
        stride_dob, stride_dosq,
        stride_gb, stride_gsq,
        stride_ob, stride_osq,
        stride_dvb, stride_dvsq,
        stride_dgb, stride_dgsq,
        stride_dkb, stride_dksq,
        n_rays, n_sq, c_dir, c_kn,
        max_len: tl.constexpr,
        n_ray_blocks: tl.constexpr,
        n_kn_c_blocks: tl.constexpr,
        BLOCK_R: tl.constexpr,
        BLOCK_C: tl.constexpr,
        BLOCK_SQ: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        b = tl.program_id(0)
        pid_y = tl.program_id(1)

        if pid_y < n_ray_blocks:
            r_offs = pid_y * BLOCK_R + tl.arange(0, BLOCK_R)
            r_mask = r_offs < n_rays
            c_offs = tl.arange(0, BLOCK_C)
            c_mask = c_offs < c_dir
            d = tl.load(ray_dir_ptr + r_offs, mask=r_mask, other=0)
            blen = tl.load(block_lens_ptr + pid_y)
            adj = tl.zeros((BLOCK_R, BLOCK_C), dtype=tl.float32)

            do_base = dout_ptr + b * stride_dob
            g_base = g_ptr + b * stride_gb
            o_base = out_ptr + b * stride_ob
            dv_base = dv_ptr + b * stride_dvb
            dg_base = dg_ptr + b * stride_dgb
            d_c = d * c_dir

            for t in range(blen):
                sq = tl.load(ray_sq_fwd_ptr + r_offs * max_len + t, mask=r_mask, other=-1)
                valid = r_mask & (sq >= 0)
                safe_sq = tl.where(valid, sq, 0)
                vc_mask = valid[:, None] & c_mask[None, :]

                dv_ptrs = dv_base + safe_sq[:, None] * stride_dvsq + d_c[:, None] + c_offs[None, :]
                tl.store(dv_ptrs, adj.to(dv_ptr.dtype.element_ty), mask=vc_mask)

                y_ptrs = o_base + safe_sq[:, None] * stride_osq + d_c[:, None] + c_offs[None, :]
                y_val = tl.load(y_ptrs, mask=vc_mask, other=0.0).to(tl.float32)
                g_ptrs = g_base + safe_sq * stride_gsq + d
                g_val = tl.sigmoid(tl.load(g_ptrs, mask=valid, other=0.0).to(tl.float32))

                dg_val = tl.sum(adj * y_val, axis=1) * g_val * (1.0 - g_val)
                dg_ptrs = dg_base + safe_sq * stride_dgsq + d
                tl.store(dg_ptrs, dg_val.to(dg_ptr.dtype.element_ty), mask=valid)

                dy_ptrs = do_base + safe_sq[:, None] * stride_dosq + d_c[:, None] + c_offs[None, :]
                dy = tl.load(dy_ptrs, mask=vc_mask, other=0.0).to(tl.float32)
                adj = tl.where(valid[:, None], dy + g_val[:, None] * adj, adj)
        else:
            kn_pid = pid_y - n_ray_blocks
            sq_blk = kn_pid // n_kn_c_blocks
            k_blk = kn_pid % n_kn_c_blocks
            sq_offs = sq_blk * BLOCK_SQ + tl.arange(0, BLOCK_SQ)
            sq_mask = sq_offs < n_sq
            k_offs = k_blk * BLOCK_K + tl.arange(0, BLOCK_K)
            k_mask = k_offs < c_kn

            acc = tl.zeros((BLOCK_SQ, BLOCK_K), dtype=tl.float32)
            do_base = dout_ptr + b * stride_dob
            for k in tl.static_range(8):
                nsq = tl.load(kn_nbrs_ptr + sq_offs * 8 + k, mask=sq_mask, other=-1)
                valid = sq_mask & (nsq >= 0)
                safe_nsq = tl.where(valid, nsq, 0)
                w = tl.load(kn_bwd_w_ptr + sq_offs * 8 + k, mask=valid, other=0.0).to(tl.float32)
                ptrs = do_base + safe_nsq[:, None] * stride_dosq + 8 * c_dir + k_offs[None, :]
                dy_kn = tl.load(ptrs, mask=valid[:, None] & k_mask[None, :], other=0.0).to(tl.float32)
                acc += w[:, None] * dy_kn

            dk_ptrs = dkn_ptr + b * stride_dkb + sq_offs[:, None] * stride_dksq + k_offs[None, :]
            tl.store(dk_ptrs, acc.to(dkn_ptr.dtype.element_ty), mask=sq_mask[:, None] & k_mask[None, :])

    def _ensure_last_contig(t: torch.Tensor) -> torch.Tensor:
        return t if t.stride(-1) == 1 else t.contiguous()

    @triton_op("capablanca::ray_scan_mix", mutates_args=())
    def ray_scan_mix_op(
        v: torch.Tensor,
        g_logits: torch.Tensor,
        kn: torch.Tensor,
        ray_dir: torch.Tensor,
        ray_sq_rev: torch.Tensor,
        ray_sq_fwd: torch.Tensor,
        ray_block_lens: torch.Tensor,
        kn_nbrs: torch.Tensor,
        kn_inv_deg: torch.Tensor,
        kn_bwd_w: torch.Tensor,
        c_dir: int,
        c_kn: int,
        max_len: int,
    ) -> torch.Tensor:
        v = _ensure_last_contig(v)
        g_logits = _ensure_last_contig(g_logits)
        kn = _ensure_last_contig(kn)
        B, n_sq, _ = v.shape
        out = torch.empty((B, n_sq, 8 * c_dir + c_kn), device=v.device, dtype=v.dtype)

        n_rays = ray_dir.shape[0]
        n_ray_blocks = ray_block_lens.shape[0]
        block_c = triton.next_power_of_2(c_dir)
        block_sq = 16
        block_k = min(64, triton.next_power_of_2(c_kn))
        n_kn_c_blocks = triton.cdiv(c_kn, block_k)
        n_kn_blocks = triton.cdiv(n_sq, block_sq) * n_kn_c_blocks
        grid = (B, n_ray_blocks + n_kn_blocks)

        wrap_triton(_ray_scan_mix_fwd_kernel)[grid](
            v, g_logits, kn, out,
            ray_dir, ray_sq_rev, ray_block_lens,
            kn_nbrs, kn_inv_deg,
            v.stride(0), v.stride(1),
            g_logits.stride(0), g_logits.stride(1),
            kn.stride(0), kn.stride(1),
            out.stride(0), out.stride(1),
            n_rays, n_sq, c_dir, c_kn,
            max_len=max_len,
            n_ray_blocks=n_ray_blocks,
            n_kn_c_blocks=n_kn_c_blocks,
            BLOCK_R=RAY_BLOCK_R,
            BLOCK_C=block_c,
            BLOCK_SQ=block_sq,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return out

    @triton_op("capablanca::ray_scan_mix_bwd", mutates_args=())
    def ray_scan_mix_bwd_op(
        dout: torch.Tensor,
        g_logits: torch.Tensor,
        out: torch.Tensor,
        ray_dir: torch.Tensor,
        ray_sq_fwd: torch.Tensor,
        ray_block_lens: torch.Tensor,
        kn_nbrs: torch.Tensor,
        kn_bwd_w: torch.Tensor,
        c_dir: int,
        c_kn: int,
        max_len: int,
    ) -> list[torch.Tensor]:
        dout = _ensure_last_contig(dout)
        g_logits = _ensure_last_contig(g_logits)
        out = _ensure_last_contig(out)
        B, n_sq, _ = out.shape
        dv = torch.empty((B, n_sq, 8 * c_dir), device=dout.device, dtype=dout.dtype)
        dg = torch.empty((B, n_sq, 8), device=dout.device, dtype=g_logits.dtype)
        dkn = torch.empty((B, n_sq, c_kn), device=dout.device, dtype=dout.dtype)

        n_rays = ray_dir.shape[0]
        n_ray_blocks = ray_block_lens.shape[0]
        block_c = triton.next_power_of_2(c_dir)
        block_sq = 16
        block_k = min(64, triton.next_power_of_2(c_kn))
        n_kn_c_blocks = triton.cdiv(c_kn, block_k)
        n_kn_blocks = triton.cdiv(n_sq, block_sq) * n_kn_c_blocks
        grid = (B, n_ray_blocks + n_kn_blocks)

        wrap_triton(_ray_scan_mix_bwd_kernel)[grid](
            dout, g_logits, out,
            dv, dg, dkn,
            ray_dir, ray_sq_fwd, ray_block_lens,
            kn_nbrs, kn_bwd_w,
            dout.stride(0), dout.stride(1),
            g_logits.stride(0), g_logits.stride(1),
            out.stride(0), out.stride(1),
            dv.stride(0), dv.stride(1),
            dg.stride(0), dg.stride(1),
            dkn.stride(0), dkn.stride(1),
            n_rays, n_sq, c_dir, c_kn,
            max_len=max_len,
            n_ray_blocks=n_ray_blocks,
            n_kn_c_blocks=n_kn_c_blocks,
            BLOCK_R=RAY_BLOCK_R,
            BLOCK_C=block_c,
            BLOCK_SQ=block_sq,
            BLOCK_K=block_k,
            num_warps=4,
        )
        return [dv, dg, dkn]

    def _setup_context(ctx, inputs, output):
        (
            _v, g_logits, _kn,
            ray_dir, _ray_sq_rev, ray_sq_fwd, ray_block_lens,
            kn_nbrs, _kn_inv_deg, kn_bwd_w,
            c_dir, c_kn, max_len,
        ) = inputs
        ctx.save_for_backward(
            g_logits, output, ray_dir, ray_sq_fwd, ray_block_lens, kn_nbrs, kn_bwd_w
        )
        ctx.c_dir = c_dir
        ctx.c_kn = c_kn
        ctx.max_len = max_len

    def _backward(ctx, grad_out):
        g_logits, output, ray_dir, ray_sq_fwd, ray_block_lens, kn_nbrs, kn_bwd_w = ctx.saved_tensors
        dv, dg, dkn = ray_scan_mix_bwd_op(
            grad_out, g_logits, output,
            ray_dir, ray_sq_fwd, ray_block_lens, kn_nbrs, kn_bwd_w,
            ctx.c_dir, ctx.c_kn, ctx.max_len,
        )
        return dv, dg, dkn, None, None, None, None, None, None, None, None, None, None

    ray_scan_mix_op.register_autograd(_backward, setup_context=_setup_context)
else:
    ray_scan_mix_op = None
