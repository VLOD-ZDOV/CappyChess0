"""Fused Triton forward and backward kernels for MultiHeadAttentionRPB (2D RPB + Smolgen + SDPA)."""
import math
import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from torch.library import triton_op, wrap_triton
    TRITON_ATTN_AVAILABLE = True
except Exception:
    TRITON_ATTN_AVAILABLE = False

_BLOCK_M = 32
_BLOCK_N = 64


def smolgen_rpb_attn_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rpb: torch.Tensor,
    sm: torch.Tensor,
    has_sm: bool,
) -> torch.Tensor:
    """Exact PyTorch SDPA reference for attention with 2D RPB and optional Smolgen bias."""
    bias = rpb.unsqueeze(0) + sm if has_sm else rpb.unsqueeze(0)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=bias.to(q.dtype))


if TRITON_ATTN_AVAILABLE:
    @triton.jit
    def _smolgen_rpb_attn_fwd_kernel(
        q_ptr, k_ptr, v_ptr, rpb_ptr, sm_ptr, out_ptr, lse_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_rh, stride_rm, stride_rn,
        stride_smb, stride_smh, stride_smm, stride_smn,
        stride_ob, stride_oh, stride_om, stride_od,
        stride_lb, stride_lh, stride_lm,
        H, S, D,
        SCALE: tl.constexpr,
        HAS_SM: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        b = bh // H
        h = bh % H

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        m_mask = m_offs < S
        d_mask = d_offs < D

        q_base = q_ptr + b * stride_qb + h * stride_qh
        k_base = k_ptr + b * stride_kb + h * stride_kh
        v_base = v_ptr + b * stride_vb + h * stride_vh
        r_base = rpb_ptr + h * stride_rh
        sm_base = sm_ptr + b * stride_smb + h * stride_smh

        q_tile = tl.load(
            q_base + m_offs[:, None] * stride_qm + d_offs[None, :] * stride_qd,
            mask=m_mask[:, None] & d_mask[None, :],
            other=0.0,
        )

        m_i = tl.full((BLOCK_M,), float("-inf"), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_M,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        neg_inf = tl.full((BLOCK_M, BLOCK_N), float("-inf"), dtype=tl.float32)

        for start_n in range(0, S, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < S
            nd_mask = n_mask[:, None] & d_mask[None, :]
            mn_mask = m_mask[:, None] & n_mask[None, :]

            k_tile = tl.load(
                k_base + n_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd,
                mask=nd_mask,
                other=0.0,
            )
            if USE_IEEE:
                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile))
            qk = (qk * SCALE).to(tl.float32)

            r_val = tl.load(
                r_base + m_offs[:, None] * stride_rm + n_offs[None, :] * stride_rn,
                mask=mn_mask,
                other=0.0,
            ).to(tl.float32)
            qk = qk + r_val
            if HAS_SM:
                sm_val = tl.load(
                    sm_base + m_offs[:, None] * stride_smm + n_offs[None, :] * stride_smn,
                    mask=mn_mask,
                    other=0.0,
                ).to(tl.float32)
                qk = qk + sm_val

            qk = tl.where(n_mask[None, :], qk, neg_inf).to(tl.float32)
            m_ij = tl.maximum(m_i, tl.max(qk, axis=1)).to(tl.float32)
            alpha = tl.exp(m_i - m_ij).to(tl.float32)
            p = tl.exp(qk - m_ij[:, None]).to(tl.float32)
            l_i = (l_i * alpha + tl.sum(p, axis=1)).to(tl.float32)
            acc = (acc * alpha[:, None]).to(tl.float32)

            v_tile = tl.load(
                v_base + n_offs[:, None] * stride_vn + d_offs[None, :] * stride_vd,
                mask=nd_mask,
                other=0.0,
            )
            p_cast = p.to(v_tile.dtype)
            if USE_IEEE:
                acc += tl.dot(p_cast, v_tile, input_precision="ieee")
            else:
                acc += tl.dot(p_cast, v_tile)
            m_i = m_ij

        out_tile = acc / l_i[:, None]
        lse_tile = m_i + tl.log(l_i)

        o_base = out_ptr + b * stride_ob + h * stride_oh
        tl.store(
            o_base + m_offs[:, None] * stride_om + d_offs[None, :] * stride_od,
            out_tile.to(out_ptr.dtype.element_ty),
            mask=m_mask[:, None] & d_mask[None, :],
        )
        tl.store(
            lse_ptr + b * stride_lb + h * stride_lh + m_offs * stride_lm,
            lse_tile,
            mask=m_mask,
        )

    @triton.jit
    def _smolgen_rpb_attn_bwd_dq_kernel(
        q_ptr, k_ptr, v_ptr, rpb_ptr, sm_ptr, do_ptr, lse_ptr, delta_ptr,
        dq_ptr, drpb_ptr, dsm_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_rh, stride_rm, stride_rn,
        stride_smb, stride_smh, stride_smm, stride_smn,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_lb, stride_lh, stride_lm,
        stride_dqb, stride_dqh, stride_dqm, stride_dqd,
        stride_drh, stride_drm, stride_drn,
        stride_dsmb, stride_dsmh, stride_dsmm, stride_dsmn,
        H, S, D,
        SCALE: tl.constexpr,
        HAS_SM: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        b = bh // H
        h = bh % H

        m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        d_offs = tl.arange(0, BLOCK_D)
        m_mask = m_offs < S
        d_mask = d_offs < D
        md_mask = m_mask[:, None] & d_mask[None, :]

        q_base = q_ptr + b * stride_qb + h * stride_qh
        k_base = k_ptr + b * stride_kb + h * stride_kh
        v_base = v_ptr + b * stride_vb + h * stride_vh
        do_base = do_ptr + b * stride_dob + h * stride_doh
        r_base = rpb_ptr + h * stride_rh
        sm_base = sm_ptr + b * stride_smb + h * stride_smh

        q_tile = tl.load(q_base + m_offs[:, None] * stride_qm + d_offs[None, :] * stride_qd, mask=md_mask, other=0.0)
        do_tile = tl.load(do_base + m_offs[:, None] * stride_dom + d_offs[None, :] * stride_dod, mask=md_mask, other=0.0)
        lse_i = tl.load(lse_ptr + b * stride_lb + h * stride_lh + m_offs * stride_lm, mask=m_mask, other=0.0)
        delta_i = tl.load(delta_ptr + b * stride_lb + h * stride_lh + m_offs * stride_lm, mask=m_mask, other=0.0)

        dq_acc = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.float32)
        zero_mn = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

        for start_n in range(0, S, BLOCK_N):
            n_offs = start_n + tl.arange(0, BLOCK_N)
            n_mask = n_offs < S
            nd_mask = n_mask[:, None] & d_mask[None, :]
            mn_mask = m_mask[:, None] & n_mask[None, :]

            k_tile = tl.load(k_base + n_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd, mask=nd_mask, other=0.0)
            v_tile = tl.load(v_base + n_offs[:, None] * stride_vn + d_offs[None, :] * stride_vd, mask=nd_mask, other=0.0)

            if USE_IEEE:
                qk = tl.dot(q_tile, tl.trans(k_tile), input_precision="ieee")
            else:
                qk = tl.dot(q_tile, tl.trans(k_tile))
            s_ij = (qk * SCALE).to(tl.float32)
            s_ij += tl.load(r_base + m_offs[:, None] * stride_rm + n_offs[None, :] * stride_rn, mask=mn_mask, other=0.0).to(tl.float32)
            if HAS_SM:
                s_ij += tl.load(sm_base + m_offs[:, None] * stride_smm + n_offs[None, :] * stride_smn, mask=mn_mask, other=0.0).to(tl.float32)

            p_ij = tl.where(mn_mask, tl.exp(s_ij - lse_i[:, None]), zero_mn).to(tl.float32)
            if USE_IEEE:
                dp_ij = tl.dot(do_tile, tl.trans(v_tile), input_precision="ieee")
            else:
                dp_ij = tl.dot(do_tile, tl.trans(v_tile))
            ds_ij = (p_ij * (dp_ij - delta_i[:, None])).to(tl.float32)

            ds_scaled = (ds_ij * SCALE).to(k_tile.dtype)
            if USE_IEEE:
                dq_acc += tl.dot(ds_scaled, k_tile, input_precision="ieee")
            else:
                dq_acc += tl.dot(ds_scaled, k_tile)

            if HAS_SM:
                dsm_base = dsm_ptr + b * stride_dsmb + h * stride_dsmh
                tl.store(
                    dsm_base + m_offs[:, None] * stride_dsmm + n_offs[None, :] * stride_dsmn,
                    ds_ij.to(dsm_ptr.dtype.element_ty),
                    mask=mn_mask,
                )
            else:
                dr_base = drpb_ptr + h * stride_drh
                tl.atomic_add(
                    dr_base + m_offs[:, None] * stride_drm + n_offs[None, :] * stride_drn,
                    ds_ij,
                    mask=mn_mask,
                )

        dq_base = dq_ptr + b * stride_dqb + h * stride_dqh
        tl.store(
            dq_base + m_offs[:, None] * stride_dqm + d_offs[None, :] * stride_dqd,
            dq_acc.to(dq_ptr.dtype.element_ty),
            mask=md_mask,
        )

    @triton.jit
    def _smolgen_rpb_attn_bwd_dkv_kernel(
        q_ptr, k_ptr, v_ptr, rpb_ptr, sm_ptr, do_ptr, lse_ptr, delta_ptr,
        dk_ptr, dv_ptr,
        stride_qb, stride_qh, stride_qm, stride_qd,
        stride_kb, stride_kh, stride_kn, stride_kd,
        stride_vb, stride_vh, stride_vn, stride_vd,
        stride_rh, stride_rm, stride_rn,
        stride_smb, stride_smh, stride_smm, stride_smn,
        stride_dob, stride_doh, stride_dom, stride_dod,
        stride_lb, stride_lh, stride_lm,
        stride_dkb, stride_dkh, stride_dkn, stride_dkd,
        stride_dvb, stride_dvh, stride_dvn, stride_dvd,
        H, S, D,
        SCALE: tl.constexpr,
        HAS_SM: tl.constexpr,
        USE_IEEE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bh = tl.program_id(0)
        pid_n = tl.program_id(1)
        b = bh // H
        h = bh % H

        n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        d_offs = tl.arange(0, BLOCK_D)
        n_mask = n_offs < S
        d_mask = d_offs < D
        nd_mask = n_mask[:, None] & d_mask[None, :]

        q_base = q_ptr + b * stride_qb + h * stride_qh
        k_base = k_ptr + b * stride_kb + h * stride_kh
        v_base = v_ptr + b * stride_vb + h * stride_vh
        do_base = do_ptr + b * stride_dob + h * stride_doh
        r_base = rpb_ptr + h * stride_rh
        sm_base = sm_ptr + b * stride_smb + h * stride_smh

        k_tile = tl.load(k_base + n_offs[:, None] * stride_kn + d_offs[None, :] * stride_kd, mask=nd_mask, other=0.0)
        v_tile = tl.load(v_base + n_offs[:, None] * stride_vn + d_offs[None, :] * stride_vd, mask=nd_mask, other=0.0)

        dk_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        dv_acc = tl.zeros((BLOCK_N, BLOCK_D), dtype=tl.float32)
        zero_nm = tl.zeros((BLOCK_N, BLOCK_M), dtype=tl.float32)

        for start_m in range(0, S, BLOCK_M):
            m_offs = start_m + tl.arange(0, BLOCK_M)
            m_mask = m_offs < S
            md_mask = m_mask[:, None] & d_mask[None, :]
            nm_mask = n_mask[:, None] & m_mask[None, :]

            q_tile = tl.load(q_base + m_offs[:, None] * stride_qm + d_offs[None, :] * stride_qd, mask=md_mask, other=0.0)
            do_tile = tl.load(do_base + m_offs[:, None] * stride_dom + d_offs[None, :] * stride_dod, mask=md_mask, other=0.0)
            lse_m = tl.load(lse_ptr + b * stride_lb + h * stride_lh + m_offs * stride_lm, mask=m_mask, other=0.0)
            delta_m = tl.load(delta_ptr + b * stride_lb + h * stride_lh + m_offs * stride_lm, mask=m_mask, other=0.0)

            if USE_IEEE:
                qk_T = tl.dot(k_tile, tl.trans(q_tile), input_precision="ieee")
            else:
                qk_T = tl.dot(k_tile, tl.trans(q_tile))
            s_T = (qk_T * SCALE).to(tl.float32)
            s_T += tl.load(r_base + m_offs[None, :] * stride_rm + n_offs[:, None] * stride_rn, mask=nm_mask, other=0.0).to(tl.float32)
            if HAS_SM:
                s_T += tl.load(sm_base + m_offs[None, :] * stride_smm + n_offs[:, None] * stride_smn, mask=nm_mask, other=0.0).to(tl.float32)

            p_T = tl.where(nm_mask, tl.exp(s_T - lse_m[None, :]), zero_nm).to(tl.float32)
            p_T_cast = p_T.to(do_tile.dtype)
            if USE_IEEE:
                dv_acc += tl.dot(p_T_cast, do_tile, input_precision="ieee")
                dp_T = tl.dot(v_tile, tl.trans(do_tile), input_precision="ieee")
            else:
                dv_acc += tl.dot(p_T_cast, do_tile)
                dp_T = tl.dot(v_tile, tl.trans(do_tile))

            ds_T = (p_T * (dp_T - delta_m[None, :])).to(tl.float32)
            ds_T_scaled = (ds_T * SCALE).to(q_tile.dtype)
            if USE_IEEE:
                dk_acc += tl.dot(ds_T_scaled, q_tile, input_precision="ieee")
            else:
                dk_acc += tl.dot(ds_T_scaled, q_tile)

        dk_base = dk_ptr + b * stride_dkb + h * stride_dkh
        dv_base = dv_ptr + b * stride_dvb + h * stride_dvh
        tl.store(
            dk_base + n_offs[:, None] * stride_dkn + d_offs[None, :] * stride_dkd,
            dk_acc.to(dk_ptr.dtype.element_ty),
            mask=nd_mask,
        )
        tl.store(
            dv_base + n_offs[:, None] * stride_dvn + d_offs[None, :] * stride_dvd,
            dv_acc.to(dv_ptr.dtype.element_ty),
            mask=nd_mask,
        )

    @triton_op("capablanca::smolgen_rpb_attn_fwd", mutates_args=())
    def _smolgen_rpb_attn_fwd_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rpb: torch.Tensor,
        sm: torch.Tensor,
        has_sm: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        rpb = rpb.contiguous()
        sm_c = sm.contiguous() if has_sm else sm
        B, H, S, D = q.shape
        out = torch.empty_like(q)
        lse = torch.empty((B, H, S), device=q.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(D))
        grid = (B * H, triton.cdiv(S, _BLOCK_M))
        use_ieee = q.dtype == torch.float32
        wrap_triton(_smolgen_rpb_attn_fwd_kernel)[grid](
            q, k, v, rpb, sm_c, out, lse,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            rpb.stride(0), rpb.stride(1), rpb.stride(2),
            sm_c.stride(0), sm_c.stride(1), sm_c.stride(2), sm_c.stride(3),
            out.stride(0), out.stride(1), out.stride(2), out.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            H, S, D,
            SCALE=1.0 / math.sqrt(D),
            HAS_SM=has_sm,
            USE_IEEE=use_ieee,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_D=block_d,
            num_warps=4,
        )
        return out, lse

    @triton_op("capablanca::smolgen_rpb_attn_bwd", mutates_args=())
    def _smolgen_rpb_attn_bwd_op(
        grad_out: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rpb: torch.Tensor,
        sm: torch.Tensor,
        out: torch.Tensor,
        lse: torch.Tensor,
        has_sm: bool,
    ) -> list[torch.Tensor]:
        do = grad_out.contiguous()
        q = q.contiguous()
        k = k.contiguous()
        v = v.contiguous()
        rpb = rpb.contiguous()
        sm_c = sm.contiguous() if has_sm else sm
        out = out.contiguous()
        lse = lse.contiguous()

        B, H, S, D = q.shape
        delta = (out.float() * do.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)

        if has_sm:
            d_sm = torch.empty((B, H, S, S), device=q.device, dtype=sm_c.dtype)
            d_rpb_buf = torch.empty((1, 1, 1), device=q.device, dtype=torch.float32)
        else:
            d_sm = torch.empty((1, 1, 1, 1), device=q.device, dtype=q.dtype)
            d_rpb_buf = torch.zeros((H, S, S), device=q.device, dtype=torch.float32)

        block_d = max(16, triton.next_power_of_2(D))
        use_ieee = q.dtype == torch.float32
        scale = 1.0 / math.sqrt(D)

        grid_m = (B * H, triton.cdiv(S, _BLOCK_M))
        wrap_triton(_smolgen_rpb_attn_bwd_dq_kernel)[grid_m](
            q, k, v, rpb, sm_c, do, lse, delta,
            dq, d_rpb_buf, d_sm,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            rpb.stride(0), rpb.stride(1), rpb.stride(2),
            sm_c.stride(0), sm_c.stride(1), sm_c.stride(2), sm_c.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            dq.stride(0), dq.stride(1), dq.stride(2), dq.stride(3),
            d_rpb_buf.stride(0), d_rpb_buf.stride(1), d_rpb_buf.stride(2),
            d_sm.stride(0), d_sm.stride(1), d_sm.stride(2), d_sm.stride(3),
            H, S, D,
            SCALE=scale,
            HAS_SM=has_sm,
            USE_IEEE=use_ieee,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_D=block_d,
            num_warps=4,
        )

        grid_n = (B * H, triton.cdiv(S, _BLOCK_N))
        wrap_triton(_smolgen_rpb_attn_bwd_dkv_kernel)[grid_n](
            q, k, v, rpb, sm_c, do, lse, delta,
            dk, dv,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            rpb.stride(0), rpb.stride(1), rpb.stride(2),
            sm_c.stride(0), sm_c.stride(1), sm_c.stride(2), sm_c.stride(3),
            do.stride(0), do.stride(1), do.stride(2), do.stride(3),
            lse.stride(0), lse.stride(1), lse.stride(2),
            dk.stride(0), dk.stride(1), dk.stride(2), dk.stride(3),
            dv.stride(0), dv.stride(1), dv.stride(2), dv.stride(3),
            H, S, D,
            SCALE=scale,
            HAS_SM=has_sm,
            USE_IEEE=use_ieee,
            BLOCK_M=_BLOCK_M,
            BLOCK_N=_BLOCK_N,
            BLOCK_D=block_d,
            num_warps=4,
        )

        if has_sm:
            d_rpb = d_sm.float().sum(dim=0).to(rpb.dtype)
        else:
            d_rpb = d_rpb_buf.to(rpb.dtype)
        return [dq, dk, dv, d_rpb, d_sm]

    def _setup_context(ctx, inputs, output):
        q, k, v, rpb, sm, has_sm = inputs
        out, lse = output
        ctx.save_for_backward(q, k, v, rpb, sm, out, lse)
        ctx.has_sm = has_sm

    def _backward(ctx, *grads):
        grad_out = grads[0][0] if (len(grads) == 1 and isinstance(grads[0], (list, tuple))) else grads[0]
        q, k, v, rpb, sm, out, lse = ctx.saved_tensors
        dq, dk, dv, d_rpb, d_sm = _smolgen_rpb_attn_bwd_op(
            grad_out, q, k, v, rpb, sm, out, lse, ctx.has_sm,
        )
        return dq, dk, dv, d_rpb, d_sm if ctx.has_sm else None, None

    _smolgen_rpb_attn_fwd_op.register_autograd(_backward, setup_context=_setup_context)

    def smolgen_rpb_attn_op(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        rpb: torch.Tensor,
        sm: torch.Tensor,
        has_sm: bool,
    ) -> torch.Tensor:
        """Fused attention with 2D RPB and optional Smolgen bias."""
        return _smolgen_rpb_attn_fwd_op(q, k, v, rpb, sm, has_sm)[0]
else:
    smolgen_rpb_attn_op = None
