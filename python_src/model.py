# model.py — Neural network for Capablanca Chess (10×8 board)
# Architecture: AlphaZero-style residual network
# Input:  (batch, 139, 8, 10)  — 139 feature planes (8 history × 17 + 3 meta)
# Output: policy (batch, 7000), wdl (batch, 3) Win/Draw/Loss logits, plus
#         optional moves-left (batch, 1) and future-move (batch, 7000) heads

import hashlib
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from .ray_scan_triton import (
        TRITON_AVAILABLE,
        build_ray_and_knight_tables,
        ray_scan_mix_op,
    )
except ImportError:
    from ray_scan_triton import (
        TRITON_AVAILABLE,
        build_ray_and_knight_tables,
        ray_scan_mix_op,
    )

try:
    from .smolgen_attn_triton import TRITON_ATTN_AVAILABLE, smolgen_rpb_attn_op
except ImportError:
    from smolgen_attn_triton import TRITON_ATTN_AVAILABLE, smolgen_rpb_attn_op

# Policy vector layout (must match Rust engine):
#   0..6400        : from_sq * 80 + to_sq  (normal moves)
#   6400..7000     : promotions, 6400 + (from_file*10 + to_file)*6 + piece
POLICY_SIZE = 7000  # was 6880; max promotion index = 6400+99*6+5 = 6999

# Bottleneck channels of the dense policy/future head before the final Linear;
# sets the rank of the map to 7000 logits (8 was too low-rank).
POLICY_HEAD_CHANNELS = 32

ARCH_FIELDS = (
    "num_channels", "num_res_blocks", "num_transformer_blocks",
    "transformer_heads", "enable_mlh", "enable_future", "qkv_bias",
    "use_rmsnorm", "piece_embed_dim", "qk_norm", "gated_attention",
    "swiglu", "attn_policy", "smolgen_dim", "ffn_mult",
    "restricted_policy", "abs_pos_embed", "wide_value", "num_registers",
    "value_residual", "hyper_streams", "dca_k", "res_block_type",
    "global_pool_interval",
    "smolgen_mode", "ray_scan", "attn_value_head", "kv_heads",
    "ffn_mult_schedule", "interleave_conv", "loop_blocks",
    "early_exit_layer", "enable_attack_head", "enable_hl_gauss_value",
    "enable_q_head", "canon_layers", "enable_optimistic_policy",
    "enable_value_error_head", "enable_mtp", "los_bias",
)


def architecture_dict(net) -> dict:
    """Serializable architecture description, independent of training config."""
    return {name: getattr(net, name) for name in ARCH_FIELDS}


def architecture_hash(arch: dict) -> str:
    payload = json.dumps(arch, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def architecture_mismatch(saved: dict, current: dict) -> dict:
    """Fields that differ between a checkpoint and the requested architecture."""
    return {k: {"saved": saved.get(k), "current": current.get(k)}
            for k in ARCH_FIELDS if saved.get(k) != current.get(k)}


def _gn_groups(channels: int) -> int:
    """GroupNorm with 8 channels per group. No running stats, so batch=1 MCTS
    inference and a shifting data distribution are safe. weight/bias are
    shape-compatible with BatchNorm checkpoints (strict=False loads)."""
    return max(1, channels // 8)


class ConvBnRelu(nn.Module):
    """Conv → GroupNorm → Mish.
    Mish (LC0 BT3+): x * tanh(softplus(x))."""
    def __init__(self, in_ch, out_ch, kernel=3, padding=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel, padding=padding, bias=False),
            nn.GroupNorm(_gn_groups(out_ch), out_ch),
            nn.Mish(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class RelativePositionBias(nn.Module):
    """2D learnable position bias over board geometry (Swin/T5-style).

    One learnable bias per (Δrank, Δfile) offset, shared by all square pairs
    with that offset (a knight move is always the same delta). Δrank has 15
    values, Δfile 19: heads × 285 = 2280 parameters at 8 heads. Cheap
    alternative to Smolgen, which is position-dependent.
    """
    def __init__(self, heads: int, board_h: int = 8, board_w: int = 10):
        super().__init__()
        self.heads = heads
        self.board_h = board_h
        self.board_w = board_w
        n_dr = 2 * board_h - 1   # 15
        n_df = 2 * board_w - 1   # 19
        # Zero init: starts as plain MHA.
        self.bias_table = nn.Parameter(torch.zeros(heads, n_dr * n_df))

        # Precomputed index map (n_sq, n_sq) for O(1) lookup at forward time.
        n_sq = board_h * board_w
        indices = torch.zeros(n_sq, n_sq, dtype=torch.long)
        for i in range(n_sq):
            ri, fi = i // board_w, i % board_w
            for j in range(n_sq):
                rj, fj = j // board_w, j % board_w
                dr = rj - ri + (board_h - 1)  # → [0, n_dr-1]
                df = fj - fi + (board_w - 1)  # → [0, n_df-1]
                indices[i, j] = dr * n_df + df
        self.register_buffer("relative_indices", indices, persistent=False)

    def forward(self) -> torch.Tensor:
        # (heads, n_sq, n_sq), broadcast over the batch in attention.
        return self.bias_table[:, self.relative_indices]


class Smolgen(nn.Module):
    """Position-dependent attention bias (lc0 BT2+).

    RPB adds the same bias for a given square offset no matter what stands on
    the board. Smolgen squeezes the whole position into a short vector and
    generates per-head biases from it, so an open position and a closed one can
    attend differently.

    The expensive part — the projection to all n_sq² square pairs — is SHARED
    between blocks (one weight for the whole net); only the small compress/dense
    stack is per block. Zero-init on the shared weight means the net starts out
    behaving exactly as if smolgen were absent, and learns its way in.
    """

    def __init__(self, d_model: int, heads: int, n_sq: int, shared: nn.Module,
                 gen: int = 128, compress: int = 16, use_rmsnorm: bool = False,
                 mode: str = "dense", rank: int = 16,
                 board_h: int = 8, board_w: int = 10):
        super().__init__()
        if mode not in ("dense", "reachable", "lowrank"):
            raise ValueError(f"smolgen_mode must be dense|reachable|lowrank, got {mode!r}")
        self.heads, self.n_sq, self.gen = heads, n_sq, gen
        self.mode, self.rank = mode, rank
        self.compress = nn.Linear(d_model, compress, bias=False)
        self.dense1 = nn.Linear(n_sq * compress, gen * 2, bias=False)
        self.ln1 = _make_norm(gen * 2, use_rmsnorm)
        self.dense2 = nn.Linear(gen * 2, heads * gen, bias=False)
        self.ln2 = _make_norm(heads * gen, use_rmsnorm)
        self.shared = shared          # shared by all blocks
        if mode == "reachable":
            pairs = reachable_normal_pairs(board_h, board_w)
            self.register_buffer("pair_idx", torch.tensor(pairs, dtype=torch.long),
                                 persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D) — board squares only (registers do not go here).
        B = x.shape[0]
        y = self.compress(x[:, -self.n_sq:]).flatten(1)     # (B, n_sq*compress)
        y = F.silu(self.ln1(self.dense1(y)))
        y = F.silu(self.ln2(self.dense2(y)))                # (B, heads*gen)
        y = self.shared(y.view(B * self.heads, self.gen))
        if self.mode == "reachable":
            full = y.new_zeros((B * self.heads, self.n_sq * self.n_sq))
            y = full.index_copy(1, self.pair_idx, y)
        elif self.mode == "lowrank":
            u, v = y.view(B * self.heads, 2, self.n_sq, self.rank).unbind(dim=1)
            y = torch.matmul(u, v.transpose(1, 2)) * (self.rank ** -0.5)
        return y.view(B, self.heads, self.n_sq, self.n_sq)


class LosXRayEncoder(nn.Module):
    """Exact 4-channel line-of-sight & 1-blocker X-ray geometry maps (B, 4, 80, 80).

    Channels:
      0: unobstructed orthogonal ray (R/Q/C direct line of sight)
      1: unobstructed diagonal ray (B/Q/A direct line of sight)
      2: 1-blocker orthogonal ray (pin / skewer / X-ray)
      3: 1-blocker diagonal ray (pin / skewer / X-ray)
    Zero learnable parameters; all index tables are non-persistent buffers.
    """

    N_CHANNELS = 4

    def __init__(self, board_h: int = 8, board_w: int = 10):
        super().__init__()
        n_sq = board_h * board_w
        max_between = max(board_h, board_w) - 2
        orth_mask = torch.zeros(n_sq, n_sq, dtype=torch.bool)
        diag_mask = torch.zeros(n_sq, n_sq, dtype=torch.bool)
        between_idx = torch.full((n_sq, n_sq, max_between), n_sq, dtype=torch.long)

        for i in range(n_sq):
            ri, fi = divmod(i, board_w)
            for j in range(n_sq):
                if i == j:
                    continue
                rj, fj = divmod(j, board_w)
                dr, df = rj - ri, fj - fi
                is_orth = (dr == 0) or (df == 0)
                is_diag = abs(dr) == abs(df)
                if not (is_orth or is_diag):
                    continue
                if is_orth:
                    orth_mask[i, j] = True
                else:
                    diag_mask[i, j] = True
                sr = (1 if dr > 0 else (-1 if dr < 0 else 0))
                sf = (1 if df > 0 else (-1 if df < 0 else 0))
                steps = max(abs(dr), abs(df)) - 1
                for k in range(steps):
                    between_idx[i, j, k] = (ri + (k + 1) * sr) * board_w + (fi + (k + 1) * sf)

        self.register_buffer("orth_mask", orth_mask, persistent=False)
        self.register_buffer("diag_mask", diag_mask, persistent=False)
        self.register_buffer("between_idx", between_idx, persistent=False)

    def forward(self, boards: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        occ = (boards[:, :16] > 0.5).any(dim=1).flatten(1).to(torch.int16)  # (B, 80)
        occ_pad = F.pad(occ, (0, 1))                                         # (B, 81), sentinel=0
        blockers = occ_pad[:, self.between_idx].sum(dim=-1)                  # (B, 80, 80)
        is_los = blockers == 0
        is_xray = blockers == 1
        c0 = self.orth_mask & is_los
        c1 = self.diag_mask & is_los
        c2 = self.orth_mask & is_xray
        c3 = self.diag_mask & is_xray
        return torch.stack((c0, c1, c2, c3), dim=1).to(dtype)


class MultiHeadAttentionRPB(nn.Module):
    """MHA with Relative Position Bias (no Smolgen). Pre-LN style.

    `qkv_bias=False` (BT5): ~5% faster inference, no quality loss. Default
    True so existing checkpoints load; the flag is --no-qkv-bias.

    `qk_norm=True` normalises Q and K over the head dimension before the dot
    product, so attention logits cannot saturate the softmax at a high LR.
    """
    def __init__(self, d_model: int, heads: int = 8,
                 board_h: int = 8, board_w: int = 10,
                 qkv_bias: bool = True, qk_norm: bool = False,
                 value_residual: bool = False, smolgen: nn.Module = None,
                 gated_attention: bool = False, kv_heads: int = 0,
                 los_bias: bool = False):
        super().__init__()
        assert d_model % heads == 0, f"d_model={d_model} must be divisible by heads={heads}"
        eff_kv = heads if kv_heads == 0 else kv_heads
        if not (1 <= eff_kv <= heads and heads % eff_kv == 0):
            raise ValueError(f"kv_heads={kv_heads} must divide heads={heads}")
        self.heads = heads
        self.eff_kv = eff_kv
        self.head_dim = d_model // heads
        self.qk_norm = qk_norm
        # No explicit scale stored: F.scaled_dot_product_attention applies its own
        # 1/sqrt(head_dim) internally, so a self.scale here would be dead/misleading.
        self.qkv = nn.Linear(d_model, d_model + 2 * eff_kv * self.head_dim, bias=qkv_bias)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rpb = RelativePositionBias(heads, board_h, board_w)
        self.smolgen = smolgen
        self.los_bias = los_bias
        if los_bias:
            # Per-head scalar weights for [orth_los, diag_los, orth_xray, diag_xray].
            # Zero-initialized so warm-start from existing checkpoints is exact identity.
            self.los_bias_weight = nn.Parameter(
                torch.zeros(heads, LosXRayEncoder.N_CHANNELS))
        if qk_norm:
            self.q_norm = _make_norm(self.head_dim, use_rmsnorm=True)
            self.k_norm = _make_norm(self.head_dim, use_rmsnorm=True)
        self.value_residual = value_residual
        if value_residual:
            # One scalar per block, through a sigmoid → mixing weight in (0, 1);
            # zeros → starts at 0.5.
            self.value_res_lambda = nn.Parameter(torch.zeros(1))
        self.gated_attention = gated_attention
        if gated_attention:
            # One query-dependent gate per head (Gated Attention, NeurIPS 2025).
            self.attn_output_gate = nn.Linear(d_model, heads)

    def forward(self, x: torch.Tensor, v_first: torch.Tensor = None,
                los_maps: torch.Tensor = None):
        """Returns (out, v) — `v` is this block's value tensor so the stack can
        feed the FIRST block's values back into the later ones (ResFormer)."""
        # x: (B, S, D)
        B, S, D = x.shape
        qkv = self.qkv(x)
        if self.eff_kv == self.heads:
            q, k, v = qkv.chunk(3, dim=-1)
        else:
            kv_dim = self.eff_kv * self.head_dim
            q, k, v = qkv.split((D, kv_dim, kv_dim), dim=-1)
        if self.value_residual and v_first is not None:
            # Value residual learning (ResFormer, arXiv:2410.17897): mix in the
            # first layer's values against "value-state drain" in deep layers.
            # Only V helps, not Q or K. lam = sigmoid(0) = 0.5 at init, so the
            # block does NOT start identical to a plain one.
            lam = torch.sigmoid(self.value_res_lambda)
            v = (1.0 - lam) * v + lam * v_first
        # Hand upward the mixed values in (B, S, kv_dim) form, before the head split.
        v_out = v
        return self._attend_heads(q, k, v, x, los_maps=los_maps), v_out

    def forward_qkv(self, q_input: torch.Tensor, k_input: torch.Tensor,
                    v_input: torch.Tensor,
                    los_maps: torch.Tensor = None) -> torch.Tensor:
        """Attention from independently depth-routed Q/K/V inputs.

        Inputs are already normalized. DCA uses this instead of applying one
        shared QKV projection to a single residual stream.
        """
        dim = q_input.shape[-1]
        kv_dim = self.eff_kv * self.head_dim
        bias = self.qkv.bias
        q = F.linear(q_input, self.qkv.weight[:dim], None if bias is None else bias[:dim])
        k = F.linear(k_input, self.qkv.weight[dim:dim + kv_dim],
                     None if bias is None else bias[dim:dim + kv_dim])
        v = F.linear(v_input, self.qkv.weight[dim + kv_dim:],
                     None if bias is None else bias[dim + kv_dim:])
        return self._attend_heads(q, k, v, q_input, los_maps=los_maps)

    def _attend_heads(self, q: torch.Tensor, k: torch.Tensor,
                      v: torch.Tensor, x: torch.Tensor,
                      los_maps: torch.Tensor = None) -> torch.Tensor:
        B, S, D = q.shape
        # (B, S, h, hd) → (B, h, S, hd)
        q = q.view(B, S, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.eff_kv, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.eff_kv, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        if self.eff_kv != self.heads:
            rep = self.heads // self.eff_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        # attn_mask is added to the scores before softmax, so RPB rides in as
        # an additive bias.
        rpb_h = self.rpb()                                          # (h, 80, 80)
        can_triton = (
            TRITON_ATTN_AVAILABLE
            and smolgen_rpb_attn_op is not None
            and q.is_cuda
            and rpb_h.shape[-1] == S
            and self.head_dim <= 128
            and q.dtype == k.dtype == v.dtype
            and q.dtype in (torch.float16, torch.bfloat16, torch.float32)
            and not torch.onnx.is_in_onnx_export()
            and not self.los_bias
            and os.environ.get("CAPABLANCA_TRITON_ATTN", "0") == "1"
        )
        if can_triton:
            if self.smolgen is not None:
                sm = self.smolgen(x)
                out = smolgen_rpb_attn_op(q, k, v, rpb_h, sm, True)
            else:
                out = smolgen_rpb_attn_op(q, k, v, rpb_h, q.new_empty((1, 1, 1, 1)), False)
        else:
            bias = rpb_h.unsqueeze(0)                               # (1, h, 80, 80)
            if bias.shape[-1] != S:
                # Register tokens are prepended and have no board geometry, so they
                # get a zero relative-position bias; the 80×80 board block stays in
                # the bottom-right corner.
                pad = S - bias.shape[-1]
                bias = F.pad(bias, (pad, 0, pad, 0))
            if self.smolgen is not None:
                # (B, h, 80, 80) on top of the geometric (1, h, 80, 80): the same
                # bias for all positions in the batch plus its own for each.
                sm = self.smolgen(x)
                if sm.shape[-1] != S:
                    pad = S - sm.shape[-1]
                    sm = F.pad(sm, (pad, 0, pad, 0))
                bias = bias + sm
            if self.los_bias and los_maps is not None:
                los_b = torch.einsum(
                    "hc,bcij->bhij",
                    self.los_bias_weight.to(los_maps.dtype),
                    los_maps,
                )
                if los_b.shape[-1] != S:
                    pad = S - los_b.shape[-1]
                    los_b = F.pad(los_b, (pad, 0, pad, 0))
                bias = bias + los_b
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        if self.gated_attention:
            gate = torch.sigmoid(self.attn_output_gate(x))       # (B, S, heads)
            out = out * gate.transpose(1, 2).unsqueeze(-1)
        # flatten(2) rather than view/reshape: the dynamo ONNX exporter lowers
        # it to an explicit Flatten op.
        out = out.transpose(1, 2).flatten(2)                        # (B, S, D)
        return self.out_proj(out)


def _make_norm(d_model: int, use_rmsnorm: bool):
    """LayerNorm or RMSNorm (BT5: no centering, no bias). Hand-rolled
    fallback on PyTorch without nn.RMSNorm."""
    if not use_rmsnorm:
        return nn.LayerNorm(d_model)
    if hasattr(nn, "RMSNorm"):
        return nn.RMSNorm(d_model)
    return _RMSNormFallback(d_model)


class _RMSNormFallback(nn.Module):
    """RMSNorm for PyTorch < 2.4 (no centering, only scale)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    """Gated feed-forward: (SiLU(W1 x) * W3 x) W2. `hidden` is scaled by 2/3
    so the parameter count matches the plain `Linear → Mish → Linear`
    it replaces.
    """
    def __init__(self, d_model: int, ffn_mult: int = 2):
        super().__init__()
        hidden = int(d_model * ffn_mult * 2 / 3)
        hidden = max(8, (hidden + 7) // 8 * 8)   # keep it tensor-core friendly
        self.w_in = nn.Linear(d_model, 2 * hidden)   # gate and value in one GEMM
        self.w_out = nn.Linear(hidden, d_model)

    def forward(self, x):
        gate, value = self.w_in(x).chunk(2, dim=-1)
        return self.w_out(F.silu(gate) * value)


class HyperConnection(nn.Module):
    """Manifold-constrained hyper-connections (DeepSeek, arXiv:2512.24880),
    replacing one sub-layer's residual `x = x + f(x)`.

    The residual is widened into `n` parallel streams: a pre-mapping
    aggregates them into the sub-layer input, a post-mapping scatters its
    output back, and a mixing matrix mixes the streams. Plain HC diverges at
    depth (Amax gains up to ~3000 in the paper); mHC projects the mixing matrix
    onto doubly stochastic matrices with Sinkhorn-Knopp, so mixing cannot
    amplify (gain ~1.6).

    Parameter cost `2n + n²` per sub-layer (24 at n=4); the real cost is
    activation memory, n× the residual stream.

    Init is approximately a plain residual: identical streams, uniform
    pre-mapping, a strong diagonal (identity_init) in the mixing logits so the
    Sinkhorn projection is near, not exactly, the identity.
    """

    def __init__(self, n_streams: int = 4, sinkhorn_iters: int = 8,
                 identity_init: float = 4.0):
        super().__init__()
        self.n = n_streams
        self.sinkhorn_iters = sinkhorn_iters
        self.pre = nn.Parameter(torch.zeros(n_streams))           # → softmax
        self.post = nn.Parameter(torch.ones(n_streams))
        # Logits of the stream-mixing matrix; the strong diagonal makes the
        # Sinkhorn projection start ≈ identity.
        self.res_logits = nn.Parameter(identity_init * torch.eye(n_streams))

    def mixing_matrix(self) -> torch.Tensor:
        """Sinkhorn-Knopp projection onto the Birkhoff polytope."""
        m = torch.exp(self.res_logits - self.res_logits.max())
        for _ in range(self.sinkhorn_iters):
            m = m / (m.sum(dim=1, keepdim=True) + 1e-8)
            m = m / (m.sum(dim=0, keepdim=True) + 1e-8)
        return m

    def aggregate(self, streams: torch.Tensor) -> torch.Tensor:
        """(B, S, n, D) → (B, S, D): convex combination of the streams."""
        w = torch.softmax(self.pre, dim=0).view(1, 1, -1, 1)
        return (streams * w).sum(dim=2)

    def scatter(self, streams: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        """Mix the streams, then add the sub-layer output back into each."""
        mixed = torch.einsum('ij,bsjd->bsid', self.mixing_matrix(), streams)
        return mixed + self.post.view(1, 1, -1, 1) * out.unsqueeze(2)


class GRNv3(nn.Module):
    """Input-dependent generalized residual network from DeepCrossAttention.

    Combines layer outputs with a learned per-dimension base plus a ReLU gate
    derived from each token. All-one bias preserves the residual sum; a small
    projection init keeps the input-dependent gate trainable.
    """

    def __init__(self, dim: int, num_layers: int, outputs: int):
        super().__init__()
        self.norm = _make_norm(dim, use_rmsnorm=True)
        self.proj = nn.Linear(dim, outputs, bias=False)
        # A small nonzero init keeps the ReLU gate trainable. Exact zero would
        # have zero derivative at zero and freeze the input-dependent branch.
        nn.init.normal_(self.proj.weight, std=1e-3)
        self.bias = nn.Parameter(torch.ones(outputs, num_layers, dim))

    def forward(self, layers: torch.Tensor) -> torch.Tensor:
        # layers: (L, B, S, D); output: (O, B, S, D)
        dynamic = F.relu(self.proj(self.norm(layers))).permute(3, 0, 1, 2)
        static = torch.einsum("lbsd,old->obsd", layers, self.bias)
        values = layers.permute(1, 2, 0, 3).unsqueeze(0)
        dynamic = dynamic.permute(0, 2, 3, 1).unsqueeze(-2)
        return static + torch.matmul(dynamic, values).squeeze(-2)


class Canon2D(nn.Module):
    """Lightweight 2D depthwise local token mixer before Attention/FFN (zero-init)."""

    def __init__(self, d_model: int, board_h: int = 8, board_w: int = 10):
        super().__init__()
        self.board_h = board_h
        self.board_w = board_w
        self.n_sq = board_h * board_w
        self.conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1, groups=d_model, bias=True)
        nn.init.zeros_(self.conv.weight)
        nn.init.zeros_(self.conv.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, S, D = tokens.shape
        n_reg = S - self.n_sq
        board = tokens[:, n_reg:] if n_reg > 0 else tokens
        x = board.transpose(1, 2).contiguous().view(B, D, self.board_h, self.board_w)
        delta = self.conv(x).flatten(2).transpose(1, 2)
        if n_reg > 0:
            delta = F.pad(delta, (0, 0, n_reg, 0))
        return tokens + delta


def policy_to_spatial_map(policy: torch.Tensor, board_h: int = 8, board_w: int = 10,
                          is_opponent: bool = False) -> torch.Tensor:
    """Projects a (B, 7000) policy distribution into (B, 80, 2) [from_prob, to_prob]."""
    B = policy.shape[0]
    n_sq = board_h * board_w
    normal = policy[:, :n_sq * n_sq].view(B, n_sq, n_sq)
    from_p = normal.sum(dim=2)
    to_p = normal.sum(dim=1)
    promo = policy[:, n_sq * n_sq:].view(B, board_w, board_w, AttentionPolicyHead.N_PROMO).sum(dim=-1)
    promo_from = promo.sum(dim=2)
    promo_to = promo.sum(dim=1)
    from_rank, to_rank = (1, 0) if is_opponent else (board_h - 2, board_h - 1)
    from_p = from_p + F.pad(promo_from, (from_rank * board_w, (board_h - 1 - from_rank) * board_w))
    to_p = to_p + F.pad(promo_to, (to_rank * board_w, (board_h - 1 - to_rank) * board_w))
    return torch.stack([from_p, to_p], dim=-1)


class MTPStepBlock(nn.Module):
    """One sequential latent ply-transition block conditioned on a spatial move map."""

    def __init__(self, d_model: int, board_h: int = 8, board_w: int = 10,
                 use_rmsnorm: bool = True):
        super().__init__()
        self.board_h = board_h
        self.board_w = board_w
        self.in_proj = nn.Linear(d_model + 2, d_model, bias=False)
        self.norm1 = _make_norm(d_model, use_rmsnorm)
        self.dw_conv = nn.Conv2d(d_model, d_model, kernel_size=3, padding=1,
                                 groups=d_model, bias=True)
        self.norm2 = _make_norm(d_model, use_rmsnorm)
        self.ffn = SwiGLU(d_model, ffn_mult=1)

    def forward(self, tokens: torch.Tensor, spatial_move: torch.Tensor) -> torch.Tensor:
        B, S, D = tokens.shape
        h = self.in_proj(torch.cat([tokens, spatial_move], dim=-1))
        x_2d = self.norm1(h).transpose(1, 2).contiguous().view(B, D, self.board_h, self.board_w)
        h = h + self.dw_conv(x_2d).flatten(2).transpose(1, 2)
        h = h + self.ffn(self.norm2(h))
        return h


class MultiPlyHead(nn.Module):
    """3-ply sequential MTP head (train-only): predicts move t+1 (reply) and t+2 (follow-up)."""

    def __init__(self, d_model: int, board_h: int = 8, board_w: int = 10,
                 use_rmsnorm: bool = True):
        super().__init__()
        self.board_h = board_h
        self.board_w = board_w
        self.step1 = MTPStepBlock(d_model, board_h=board_h, board_w=board_w, use_rmsnorm=use_rmsnorm)
        self.head1 = AttentionPolicyHead(
            d_model, d_head=64, d_promo=32, board_h=board_h, board_w=board_w,
            promo_from_rank=1, promo_to_rank=0,
        )
        self.step2 = MTPStepBlock(d_model, board_h=board_h, board_w=board_w, use_rmsnorm=use_rmsnorm)
        self.head2 = AttentionPolicyHead(
            d_model, d_head=64, d_promo=32, board_h=board_h, board_w=board_w,
        )

    def forward(self, tokens: torch.Tensor, move_t_probs: torch.Tensor,
                move_t1_probs: torch.Tensor = None):
        h1 = self.step1(tokens, policy_to_spatial_map(
            move_t_probs, self.board_h, self.board_w, is_opponent=False))
        reply_logits = self.head1(h1)
        t1_p = move_t1_probs if move_t1_probs is not None else F.softmax(reply_logits.detach(), dim=-1)
        h2 = self.step2(h1, policy_to_spatial_map(
            t1_p, self.board_h, self.board_w, is_opponent=True))
        followup_logits = self.head2(h2)
        return reply_logits, followup_logits


class TransformerBlock(nn.Module):
    """Pre-LN transformer encoder block: norm → MHA(RPB) → residual → norm → FFN → residual.
    Pre-LN is more stable than post-LN without a warmup schedule.

    `use_rmsnorm=True` switches LayerNorm → RMSNorm (BT5: no centering, no
    bias). `qkv_bias=False` drops the QKV bias. `swiglu=True` swaps the FFN for
    a gated one, `qk_norm=True` normalises Q/K. `dca_num_layers>0` enables
    DeepCrossAttention routing for this block. All default to the legacy
    layout so existing checkpoints load unchanged.
    """
    def __init__(self, d_model: int, heads: int = 8, ffn_mult: int = 2,
                 board_h: int = 8, board_w: int = 10,
                 qkv_bias: bool = True, use_rmsnorm: bool = False,
                 qk_norm: bool = False, swiglu: bool = False,
                 value_residual: bool = False, hyper_streams: int = 0,
                 smolgen: nn.Module = None, gated_attention: bool = False,
                 dca_num_layers: int = 0, kv_heads: int = 0,
                 canon_layers: bool = False, los_bias: bool = False):
        super().__init__()
        # 0 = a plain residual; >0 = mHC with that many parallel streams.
        self.hyper_streams = hyper_streams
        self.canon_layers = canon_layers
        if canon_layers:
            self.canon_attn = Canon2D(d_model, board_h, board_w)
            self.canon_ffn = Canon2D(d_model, board_h, board_w)
        if dca_num_layers > 0:
            self.dca_grn = GRNv3(d_model, dca_num_layers, outputs=3)
        if hyper_streams > 0:
            self.hc_attn = HyperConnection(hyper_streams)
            self.hc_ffn = HyperConnection(hyper_streams)
        self.ln1 = _make_norm(d_model, use_rmsnorm)
        self.attn = MultiHeadAttentionRPB(d_model, heads, board_h, board_w,
                                          qkv_bias=qkv_bias, qk_norm=qk_norm,
                                          value_residual=value_residual,
                                          smolgen=smolgen,
                                          gated_attention=gated_attention,
                                          kv_heads=kv_heads,
                                          los_bias=los_bias)
        self.ln2 = _make_norm(d_model, use_rmsnorm)
        self.ffn = SwiGLU(d_model, ffn_mult) if swiglu else nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.Mish(inplace=True),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x: torch.Tensor, v_first: torch.Tensor = None,
                los_maps: torch.Tensor = None):
        if self.hyper_streams == 0:
            h_attn = self.canon_attn(x) if self.canon_layers else x
            attn_out, v = self.attn(self.ln1(h_attn), v_first, los_maps=los_maps)
            x = x + attn_out
            h_ffn = self.canon_ffn(x) if self.canon_layers else x
            x = x + self.ffn(self.ln2(h_ffn))
            return x, v
        # x is the widened residual: (B, S, n, D)
        h = self.hc_attn.aggregate(x)
        if self.canon_layers:
            h = self.canon_attn(h)
        attn_out, v = self.attn(self.ln1(h), v_first, los_maps=los_maps)
        x = self.hc_attn.scatter(x, attn_out)
        h = self.hc_ffn.aggregate(x)
        if self.canon_layers:
            h = self.canon_ffn(h)
        x = self.hc_ffn.scatter(x, self.ffn(self.ln2(h)))
        return x, v

    def forward_dca(self, layers: torch.Tensor,
                    los_maps: torch.Tensor = None) -> torch.Tensor:
        q_input, k_input, v_input = self.dca_grn(layers)
        attn_out = self.attn.forward_qkv(
            self.ln1(q_input), self.ln1(k_input), self.ln1(v_input),
            los_maps=los_maps)
        ff_out = self.ffn(self.ln2(attn_out + q_input))
        return ff_out + attn_out


class AttentionPolicyHead(nn.Module):
    """Bilinear from→to policy head (lc0 BT3+ "attention policy").

    The policy index layout is already an 80×80 matrix: a normal move encodes as
    `from_sq * 80 + to_sq` (indices 0..6399, see Board::move_to_idx in lib.rs).
    So the logits can be a scaled dot product between a per-square "from"
    projection and a per-square "to" projection of the trunk's own 80 tokens,
    instead of a `Linear(C*80 → 7000)`.

    Why: on a 256ch × 15 + 4tb net the dense policy and future heads are
    17.9M parameters *each* — 63% of the 56.6M network — while the trunk is
    20.8M. This head is ~0.18M, and one learned from→to rule is shared across
    all 6400 square pairs.

    Promotions occupy 6400 + (from_file*10 + to_file)*6 + promo_idx, i.e. exactly
    600 slots (6400..6999). In canonical coordinates our pawns always promote
    from rank 6 to rank 7, so those logits come from the rank-6 and rank-7
    tokens through a second, smaller bilinear form.
    """

    N_PROMO = 6          # Q R B N A C — order fixed by Board::move_to_idx

    def __init__(self, channels: int, d_head: int = 128, d_promo: int = 64,
                 board_h: int = 8, board_w: int = 10,
                 promo_from_rank: int = None, promo_to_rank: int = None):
        super().__init__()
        self.board_h, self.board_w = board_h, board_w
        self.d_head, self.d_promo = d_head, d_promo
        self.promo_from_rank = (board_h - 2) if promo_from_rank is None else promo_from_rank
        self.promo_to_rank = (board_h - 1) if promo_to_rank is None else promo_to_rank
        self.q_proj = nn.Linear(channels, d_head)
        self.k_proj = nn.Linear(channels, d_head)
        # Promotions: from-file token → one query per promotion piece.
        self.promo_q = nn.Linear(channels, self.N_PROMO * d_promo)
        self.promo_k = nn.Linear(channels, d_promo)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """tokens: (B, 80, C) in row-major square order → (B, 7000) logits."""
        B = tokens.shape[0]
        W = self.board_w
        q = self.q_proj(tokens)                                   # (B, 80, d)
        k = self.k_proj(tokens)                                   # (B, 80, d)
        # (B, 80, 80) with [i, j] = from square i to square j, then row-major
        # flatten → index i*80 + j, exactly the normal-move encoding.
        normal = torch.matmul(q, k.transpose(1, 2)) * (self.d_head ** -0.5)
        normal = normal.flatten(1)                                # (B, 6400)

        # Canonical promotions: rank 6 → rank 7 for side-to-move (or 1 → 0 for opponent).
        fr, tr = self.promo_from_rank, self.promo_to_rank
        from_tok = tokens[:, fr * W: (fr + 1) * W]                # (B, 10, C)
        to_tok   = tokens[:, tr * W: (tr + 1) * W]                # (B, 10, C)
        pq = self.promo_q(from_tok).view(B, W, self.N_PROMO, self.d_promo)
        pk = self.promo_k(to_tok)                                              # (B, 10, d)
        # → (B, from_file, to_file, promo); flattening gives
        #   f*60 + t*6 + p = (f*10 + t)*6 + p, matching the 6400+ layout.
        promo = torch.einsum('bfpd,btd->bftp', pq, pk) * (self.d_promo ** -0.5)
        promo = promo.flatten(1)                                  # (B, 600)
        return torch.cat([normal, promo], dim=1)                  # (B, 7000)


class ChessRayMix(nn.Module):
    """Differentiable 8-ray occlusion-aware line-of-sight scan + 1-hop knight graph."""

    def __init__(self, d_model: int, board_h: int = 8, board_w: int = 10,
                 use_rmsnorm: bool = True):
        super().__init__()
        self.board_h = board_h
        self.board_w = board_w
        n_sq = board_h * board_w
        self.n_sq = n_sq
        self.c_dir = max(16, d_model // 16)
        self.c_kn = max(32, d_model // 4)
        self.ray_max_len = max(board_h, board_w)
        self.use_triton = True
        self.norm = _make_norm(d_model, use_rmsnorm)
        self.val_proj = nn.Linear(d_model, 8 * self.c_dir, bias=False)
        self.gate_proj = nn.Linear(d_model, 8, bias=True)
        self.kn_proj = nn.Linear(d_model, self.c_kn, bias=False)
        self.out_proj = nn.Linear(8 * self.c_dir + self.c_kn, d_model, bias=True)

        dirs = ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1))
        stride = n_sq + 1
        flat_next = torch.empty(8 * stride, dtype=torch.long)
        for d, (dr, df) in enumerate(dirs):
            base = d * stride
            for sq in range(n_sq):
                r, f = divmod(sq, board_w)
                nr, nc = r + dr, f + df
                if 0 <= nr < board_h and 0 <= nc < board_w:
                    flat_next[base + sq] = base + nr * board_w + nc
                else:
                    flat_next[base + sq] = base + n_sq
            flat_next[base + n_sq] = base + n_sq
        self.register_buffer("flat_next", flat_next, persistent=False)

        kn_adj = torch.zeros(n_sq, n_sq, dtype=torch.float32)
        kn_deltas = ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1))
        for sq in range(n_sq):
            r, f = divmod(sq, board_w)
            nbrs = []
            for dr, df in kn_deltas:
                nr, nc = r + dr, f + df
                if 0 <= nr < board_h and 0 <= nc < board_w:
                    nbrs.append(nr * board_w + nc)
            if nbrs:
                w = 1.0 / len(nbrs)
                for nsq in nbrs:
                    kn_adj[sq, nsq] = w
        self.register_buffer("knight_adj", kn_adj, persistent=False)

        for name, tbl in build_ray_and_knight_tables(board_h, board_w).items():
            self.register_buffer(name, tbl, persistent=False)

    def _forward_reference(self, tokens: torch.Tensor) -> torch.Tensor:
        B = tokens.shape[0]
        h = self.norm(tokens)
        v = self.val_proj(h).view(B, self.n_sq, 8, self.c_dir).permute(0, 2, 1, 3)
        v = F.pad(v, (0, 0, 0, 1)).reshape(B, 8 * (self.n_sq + 1), self.c_dir)
        g = torch.sigmoid(self.gate_proj(h)).permute(0, 2, 1).unsqueeze(-1)
        g = F.pad(g, (0, 0, 0, 1)).reshape(B, 8 * (self.n_sq + 1), 1)
        v_next = v[:, self.flat_next]
        g_next = g[:, self.flat_next]
        state = v_next
        steps = max(self.board_h, self.board_w) - 2
        for _ in range(steps):
            state = v_next + g_next * state[:, self.flat_next]
        ray_feat = (
            state.view(B, 8, self.n_sq + 1, self.c_dir)[:, :, :self.n_sq, :]
            .permute(0, 2, 1, 3)
            .reshape(B, self.n_sq, 8 * self.c_dir)
        )
        kn = torch.matmul(self.knight_adj.to(h.dtype), self.kn_proj(h))
        return tokens + self.out_proj(torch.cat([ray_feat, kn], dim=-1))

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        if (
            self.use_triton
            and TRITON_AVAILABLE
            and tokens.is_cuda
            and not torch.onnx.is_in_onnx_export()
        ):
            h = self.norm(tokens)
            # Single fused GEMM feeds the ray scan and knight gather kernels.
            w_cat = torch.cat((self.val_proj.weight, self.gate_proj.weight, self.kn_proj.weight), dim=0)
            proj = F.linear(h, w_cat)
            v_dim = 8 * self.c_dir
            v_in = proj[..., :v_dim]
            g_in = proj[..., v_dim:v_dim + 8] + self.gate_proj.bias
            kn_in = proj[..., v_dim + 8:]
            mix = ray_scan_mix_op(
                v_in, g_in, kn_in,
                self.ray_dir, self.ray_sq_rev, self.ray_sq_fwd, self.ray_block_lens,
                self.kn_nbrs, self.kn_inv_deg, self.kn_bwd_w,
                self.c_dir, self.c_kn, self.ray_max_len,
            )
            return tokens + self.out_proj(mix)
        return self._forward_reference(tokens)


class AttentionValueHead(nn.Module):
    """Cross-attention pooling value head over board square tokens."""

    def __init__(self, channels: int, v_hid: int = 512, num_queries: int = 4,
                 use_rmsnorm: bool = True):
        super().__init__()
        self.num_queries = num_queries
        self.heads = 4 if channels % 4 == 0 else 1
        self.head_dim = channels // self.heads
        self.queries = nn.Parameter(torch.randn(1, num_queries, channels) * 0.02)
        self.q_proj = nn.Linear(channels, channels, bias=False)
        self.k_proj = nn.Linear(channels, channels, bias=False)
        self.v_proj = nn.Linear(channels, channels, bias=False)
        self.norm = _make_norm(num_queries * channels, use_rmsnorm)
        self.fc1 = nn.Linear(num_queries * channels, v_hid)
        self.fc2 = nn.Linear(v_hid, 3)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        B, S, C = tokens.shape
        q = self.q_proj(self.queries.expand(B, -1, -1)).view(
            B, self.num_queries, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(tokens).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(tokens).view(B, S, self.heads, self.head_dim).transpose(1, 2)
        pooled = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(1)
        return self.fc2(F.mish(self.fc1(self.norm(pooled))))


def reachable_normal_pairs(board_h: int = 8, board_w: int = 10):
    """Normal move indices `from_sq * n_sq + to_sq` reachable by queen or knight."""
    n_sq = board_h * board_w
    out = []
    for f in range(n_sq):
        fr, fc = divmod(f, board_w)
        for t in range(n_sq):
            if f == t:
                continue
            tr, tc = divmod(t, board_w)
            dr, dc = tr - fr, tc - fc
            straight = dr == 0 or dc == 0 or abs(dr) == abs(dc)
            knight = (abs(dr), abs(dc)) in ((1, 2), (2, 1))
            if straight or knight:
                out.append(f * n_sq + t)
    return out


def reachable_policy_indices(board_h: int = 8, board_w: int = 10):
    """Indices of POLICY_SIZE that a legal move can ever occupy.

    Only queen lines and knight jumps are reachable (archbishop = B+N,
    chancellor = R+N add no new geometry), and a promoting pawn changes file
    by at most one.

    2672 of 7000 indices survive. The other 4328 rows of a dense
    `Linear(*, 7000)` can only learn -inf: 11.1M parameters per head (policy,
    and again future). Measured leak onto illegal moves was 0.9-10.5% depending
    on the head, so they never fully learn it.
    """
    n_sq = board_h * board_w
    out = reachable_normal_pairs(board_h, board_w)
    for ff in range(board_w):
        for tf in range(board_w):
            if abs(ff - tf) <= 1:
                for pc in range(AttentionPolicyHead.N_PROMO):
                    out.append(n_sq * n_sq + (ff * board_w + tf)
                               * AttentionPolicyHead.N_PROMO + pc)
    return out


def _shift_mask(mask: torch.Tensor, dr: int, df: int) -> torch.Tensor:
    out = torch.zeros_like(mask)
    B, H, W = mask.shape
    sr0, sr1 = max(0, -dr), H - max(0, dr)
    dr0, dr1 = max(0, dr), H - max(0, -dr)
    sf0, sf1 = max(0, -df), W - max(0, df)
    df0, df1 = max(0, df), W - max(0, -df)
    if sr1 > sr0 and sf1 > sf0:
        out[:, dr0:dr1, df0:df1] = mask[:, sr0:sr1, sf0:sf1]
    return out


def compute_attack_maps_gpu(boards: torch.Tensor) -> torch.Tensor:
    """Exact canonical attack map (B, 2, 8, 10) matching Rust Board::attacks_by."""
    occ = (boards[:, :16] > 0.5).any(dim=1)
    empty = ~occ
    out = []
    for base, pawn_dr in ((0, 1), (8, -1)):
        pawns = boards[:, base] > 0.5
        att = _shift_mask(pawns, pawn_dr, 1) | _shift_mask(pawns, pawn_dr, -1)
        kn = (boards[:, base + 1] > 0.5) | (boards[:, base + 5] > 0.5) | (boards[:, base + 6] > 0.5)
        for dr, df in ((1, 2), (1, -2), (-1, 2), (-1, -2), (2, 1), (2, -1), (-2, 1), (-2, -1)):
            att |= _shift_mask(kn, dr, df)
        kg = boards[:, base + 7] > 0.5
        for dr in (-1, 0, 1):
            for df in (-1, 0, 1):
                if dr != 0 or df != 0:
                    att |= _shift_mask(kg, dr, df)
        b_like = (boards[:, base + 2] > 0.5) | (boards[:, base + 5] > 0.5) | (boards[:, base + 4] > 0.5)
        for dr, df in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            cur = b_like
            for _ in range(7):
                nxt = _shift_mask(cur, dr, df)
                att |= nxt
                cur = nxt & empty
        r_like = (boards[:, base + 3] > 0.5) | (boards[:, base + 6] > 0.5) | (boards[:, base + 4] > 0.5)
        for dr, df in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cur = r_like
            for _ in range(9):
                nxt = _shift_mask(cur, dr, df)
                att |= nxt
                cur = nxt & empty
        out.append(att)
    return torch.stack(out, dim=1).to(torch.float32)


def hl_gauss_targets(q: torch.Tensor, n_bins: int = 21, sigma: float = 0.12) -> torch.Tensor:
    """HL-Gauss smoothed categorical value target over [-1, 1] (Farebrother 2024)."""
    edges = torch.linspace(-1.0, 1.0, n_bins + 1, device=q.device, dtype=torch.float32)
    q_c = q.float().clamp(-1.0, 1.0).unsqueeze(-1)
    sqrt2_sig = sigma * (2.0 ** 0.5)
    cdf = 0.5 * (1.0 + torch.erf((edges.unsqueeze(0) - q_c) / sqrt2_sig))
    probs = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(0.0)
    return probs / probs.sum(dim=-1, keepdim=True).clamp_min(1e-8)


class RestrictedPolicyHead(nn.Module):
    """Dense policy head whose Linear emits only the 2672 reachable logits,
    scattered into a 7000-wide vector filled with NEG; the output shape is
    unchanged for loss, MCTS and ONNX.
    """

    NEG = -1e4

    def __init__(self, channels: int, board_h: int = 8, board_w: int = 10):
        super().__init__()
        idx = reachable_policy_indices(board_h, board_w)
        self.register_buffer("index", torch.tensor(idx, dtype=torch.long),
                             persistent=False)
        self.n_out = len(idx)
        self.body = nn.Sequential(
            nn.Conv2d(channels, POLICY_HEAD_CHANNELS, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(POLICY_HEAD_CHANNELS), POLICY_HEAD_CHANNELS),
            nn.Mish(inplace=True),
            nn.Flatten(),
        )
        self.fc = nn.Linear(POLICY_HEAD_CHANNELS * board_h * board_w, self.n_out)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.fc(self.body(x))
        full = h.new_full((h.shape[0], POLICY_SIZE), self.NEG)
        return full.index_copy(1, self.index, h)


class ResBlock(nn.Module):
    """Residual block with squeeze-excitation; Mish after the skip add (post-activation)."""

    def __init__(self, channels: int, se_ratio: int = 8, global_mix=None):
        super().__init__()
        self.global_mix = global_mix
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1   = nn.GroupNorm(_gn_groups(channels), channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2   = nn.GroupNorm(_gn_groups(channels), channels)

        # Squeeze-Excitation
        se_ch = max(channels // se_ratio, 1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, se_ch),
            nn.Mish(inplace=True),
            nn.Linear(se_ch, channels * 2),  # scale + bias
        )

    def forward(self, x):
        residual = x
        out = F.mish(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        # SE gating
        se = self.se(out)                                   # (B, C*2)
        scale, bias = se.chunk(2, dim=1)
        scale = torch.sigmoid(scale).view(-1, out.size(1), 1, 1)
        bias  = bias.view(-1, out.size(1), 1, 1)
        out   = out * scale + bias
        if self.global_mix is not None:
            out = out + self.global_mix(out)

        return F.mish(out + residual)


class GlobalChannelMix(nn.Module):
    """Pooled global context with cross-channel mixing, broadcast to every square."""

    def __init__(self, channels: int):
        super().__init__()
        hidden = max(1, channels // 8)
        self.reduce = nn.Linear(channels, hidden)
        self.expand = nn.Linear(hidden, channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pooled = x.mean(dim=(2, 3))
        return self.expand(F.mish(self.reduce(pooled))).view(-1, x.shape[1], 1, 1)


class BottleneckResBlock(nn.Module):
    """Nested 1x1 -> 3x3 -> 3x3 -> 1x1 residual block with SE."""

    def __init__(self, channels: int, se_ratio: int = 8, global_mix=None):
        super().__init__()
        hidden = max(1, channels // 2)
        self.reduce = ConvBnRelu(channels, hidden, kernel=1, padding=0)
        self.conv1 = nn.Conv2d(hidden, hidden, 3, padding=1, bias=False)
        self.bn1 = nn.GroupNorm(_gn_groups(hidden), hidden)
        self.conv2 = nn.Conv2d(hidden, hidden, 3, padding=1, bias=False)
        self.bn2 = nn.GroupNorm(_gn_groups(hidden), hidden)
        self.expand = nn.Conv2d(hidden, channels, 1, bias=False)
        self.bn_expand = nn.GroupNorm(_gn_groups(channels), channels)
        se_ch = max(hidden // se_ratio, 1)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden, se_ch),
            nn.Mish(inplace=True),
            nn.Linear(se_ch, hidden * 2),
        )
        self.global_mix = global_mix

    def forward(self, x):
        residual = x
        out = self.reduce(x)
        out = F.mish(self.bn1(self.conv1(out)))
        out = self.bn2(self.conv2(out))
        se = self.se(out)
        scale, bias = se.chunk(2, dim=1)
        scale = torch.sigmoid(scale).view(-1, out.size(1), 1, 1)
        bias = bias.view(-1, out.size(1), 1, 1)
        out = out * scale + bias
        if self.global_mix is not None:
            out = out + self.global_mix(out)
        out = self.bn_expand(self.expand(out))
        return F.mish(out + residual)


class CapablancaNet(nn.Module):
    """
    AlphaZero-style network for Capablanca Chess (10×8 board).

    Args:
        num_channels:   Filters per residual block (64 is the training default)
        num_res_blocks: Number of residual blocks   (5 is the training default)
    """

    # Canonical input layout with history (LC0-style, see boards_to_tensor in lib.rs):
    # Layout: 8 history slots × 17 planes/board + 3 meta = 139 planes.
    #   per history slot h ∈ 0..8 (newest=0):
    #     h*17 + 0..7   OUR pieces (P, N, B, R, Q, A, C, K) [canonical-flipped if side=1]
    #     h*17 + 8..15  THEIR pieces
    #     h*17 + 16     repetition flag
    #   136  castling (4 zones × 20 squares)
    #   137  halfmove / 100
    #   138  all-ones (CNN edge helper)
    HISTORY_LEN = 8
    PLANES_PER_BOARD = 17
    META_PLANES = 3
    INPUT_PLANES = HISTORY_LEN * PLANES_PER_BOARD + META_PLANES  # 139
    BOARD_H = 8
    BOARD_W = 10

    # MLH target = remaining half-moves / MLH_PLY_NORM, in [0, 1].
    MLH_PLY_NORM = 200.0

    def __init__(self, num_channels: int = 64, num_res_blocks: int = 5,
                 enable_mlh: bool = True,
                 num_transformer_blocks: int = 2,
                 transformer_heads: int = 8,
                 enable_future: bool = True,
                 qkv_bias: bool = True,
                 use_rmsnorm: bool = False,
                 piece_embed_dim: int = 0,
                 qk_norm: bool = False,
                 swiglu: bool = False,
                 attn_policy: bool = False,
                 num_registers: int = 0,
                 value_residual: bool = False,
                 hyper_streams: int = 0,
                 restricted_policy: bool = False,
                 abs_pos_embed: bool = False,
                 wide_value: bool = False,
                 ffn_mult: int = 2,
                 smolgen_dim: int = 0,
                 gated_attention: bool = False,
                 dca_k: int = 0,
                 res_block_type: str = "default",
                 global_pool_interval: int = 0,
                 res_branch_zero_init: bool = False,
                 smolgen_mode: str = "dense",
                 ray_scan: bool = False,
                 attn_value_head: bool = False,
                 kv_heads: int = 0,
                 ffn_mult_schedule: str = "",
                 interleave_conv: bool = False,
                 loop_blocks: int = 0,
                 early_exit_layer: int = 0,
                 enable_attack_head: bool = False,
                 enable_hl_gauss_value: bool = False,
                 enable_q_head: bool = False,
                 canon_layers: bool = False,
                 enable_optimistic_policy: bool = False,
                 enable_value_error_head: bool = False,
                 enable_mtp: bool = False,
                 los_bias: bool = False):
        super().__init__()
        if res_block_type not in ("default", "bottleneck"):
            raise ValueError("res_block_type must be 'default' or 'bottleneck'")
        if global_pool_interval < 0:
            raise ValueError("global_pool_interval must be non-negative")
        if attn_policy and restricted_policy:
            raise ValueError("attn_policy and restricted_policy are mutually exclusive")
        if dca_k < 0:
            raise ValueError("dca_k must be non-negative")
        if dca_k > 0 and num_transformer_blocks <= 0:
            raise ValueError("dca_k requires at least one transformer block")
        if dca_k > 0 and (hyper_streams > 0 or value_residual):
            raise ValueError("dca_k is mutually exclusive with hyper_streams and value_residual")
        if smolgen_mode not in ("dense", "reachable", "lowrank"):
            raise ValueError("smolgen_mode must be 'dense', 'reachable', or 'lowrank'")
        if ffn_mult_schedule not in ("", "pyramid"):
            raise ValueError("ffn_mult_schedule must be '' or 'pyramid'")
        if kv_heads < 0 or (kv_heads > 0 and num_transformer_blocks > 0 and transformer_heads % kv_heads != 0):
            raise ValueError("kv_heads must be 0 or divide transformer_heads")
        if loop_blocks < 0 or (loop_blocks > 0 and (num_transformer_blocks <= 0 or loop_blocks >= num_transformer_blocks or num_transformer_blocks % loop_blocks != 0 or dca_k > 0 or hyper_streams > 0 or ffn_mult_schedule != "")):
            raise ValueError("loop_blocks must divide num_transformer_blocks and be incompatible with dca/hyper/pyramid")
        if interleave_conv and (num_res_blocks <= 0 or num_transformer_blocks <= 0 or dca_k > 0 or hyper_streams > 0 or loop_blocks > 0):
            raise ValueError("interleave_conv requires Res+TB blocks without dca/hyper/loop_blocks")
        if early_exit_layer < 0 or (early_exit_layer > 0 and (early_exit_layer >= num_transformer_blocks or dca_k > 0 or hyper_streams > 0 or interleave_conv)):
            raise ValueError("early_exit_layer must be in [1, num_transformer_blocks-1] without dca/hyper/interleave")
        self.num_channels = num_channels
        self.num_res_blocks = num_res_blocks
        self.transformer_heads = transformer_heads
        self.enable_mlh = enable_mlh
        self.enable_future = enable_future
        self.num_transformer_blocks = num_transformer_blocks
        self.qkv_bias = qkv_bias
        self.use_rmsnorm = use_rmsnorm
        self.piece_embed_dim = piece_embed_dim
        self.qk_norm = qk_norm
        self.swiglu = swiglu
        self.attn_policy = attn_policy
        self.num_registers = num_registers
        self.value_residual = value_residual
        self.hyper_streams = hyper_streams
        self.restricted_policy = restricted_policy
        self.smolgen_dim = smolgen_dim
        self.gated_attention = gated_attention
        self.dca_k = dca_k
        self.abs_pos_embed = abs_pos_embed
        self.wide_value = wide_value
        self.ffn_mult = ffn_mult
        self.res_block_type = res_block_type
        self.global_pool_interval = global_pool_interval
        self.res_branch_zero_init = res_branch_zero_init
        self.smolgen_mode = smolgen_mode
        self.ray_scan = ray_scan
        self.attn_value_head = attn_value_head
        self.kv_heads = kv_heads
        self.ffn_mult_schedule = ffn_mult_schedule
        self.interleave_conv = interleave_conv
        self.loop_blocks = loop_blocks
        self.early_exit_layer = early_exit_layer
        self.enable_attack_head = enable_attack_head
        self.enable_hl_gauss_value = enable_hl_gauss_value
        self.enable_q_head = enable_q_head
        self.canon_layers = canon_layers
        self.enable_optimistic_policy = enable_optimistic_policy
        self.enable_value_error_head = enable_value_error_head
        self.enable_mtp = enable_mtp
        self.los_bias = los_bias
        self.policy_optimism = 0.0

        # ── Piece embedding (BT3 trick) ─────────────────────────────────────────
        # Per-square linear projection of the newest 16 piece planes (8 our +
        # 8 their), concatenated to the raw input before the input conv.
        # 0 = disabled (default, existing checkpoints load).
        if piece_embed_dim > 0:
            # Planes 0..7 our pieces, 8..15 theirs; Linear shared by all squares.
            self.piece_embed = nn.Linear(16, piece_embed_dim)
            input_planes = self.INPUT_PLANES + piece_embed_dim
        else:
            input_planes = self.INPUT_PLANES

        # ── Input tower ─────────────────────────────────────────────────────────
        self.input_conv = ConvBnRelu(input_planes, num_channels, kernel=3, padding=1)

        # ── Residual tower ───────────────────────────────────────────────────────
        blocks = []
        for i in range(num_res_blocks):
            mix_channels = max(1, num_channels // 2) if res_block_type == "bottleneck" else num_channels
            global_mix = (GlobalChannelMix(mix_channels)
                          if global_pool_interval > 0
                          and (i + 1) % global_pool_interval == 0 else None)
            if res_block_type == "bottleneck":
                blocks.append(BottleneckResBlock(num_channels, global_mix=global_mix))
            else:
                blocks.append(ResBlock(num_channels, global_mix=global_mix))
        self.res_blocks = nn.ModuleList(blocks)

        if ray_scan:
            self.ray_blocks = nn.ModuleList([
                ChessRayMix(num_channels, self.BOARD_H, self.BOARD_W, use_rmsnorm=True),
                ChessRayMix(num_channels, self.BOARD_H, self.BOARD_W, use_rmsnorm=True),
            ])

        # ── Transformer head with RPB (LC0 BT3+ inspired) ───────────────────────
        # Global attention: any two squares connect in one step (useful for
        # the Archbishop and Chancellor hybrid geometry). Per-block RPB is
        # 2280 parameters at 8 heads; Smolgen is optional (smolgen_dim).
        if num_transformer_blocks > 0:
            assert num_channels % transformer_heads == 0, \
                f"num_channels={num_channels} must be divisible by transformer_heads={transformer_heads}"
            # Smolgen projection (gen → 80×80 / reachable / lowrank) — shared by all blocks.
            if smolgen_dim > 0:
                n_sq = self.BOARD_H * self.BOARD_W
                if smolgen_mode == "reachable":
                    sg_out = len(reachable_normal_pairs(self.BOARD_H, self.BOARD_W))
                elif smolgen_mode == "lowrank":
                    sg_out = 2 * n_sq * 16
                else:
                    sg_out = n_sq * n_sq
                self.smolgen_shared = nn.Linear(smolgen_dim, sg_out, bias=False)
                nn.init.zeros_(self.smolgen_shared.weight)
            n_unique_tb = loop_blocks if loop_blocks > 0 else num_transformer_blocks
            def _tb_ffn_mult(idx: int) -> int:
                if ffn_mult_schedule == "pyramid" and idx < num_transformer_blocks // 2:
                    return max(2, ffn_mult // 2)
                return ffn_mult
            if los_bias:
                self.los_encoder = LosXRayEncoder(self.BOARD_H, self.BOARD_W)
            self.transformer_blocks = nn.ModuleList([
                TransformerBlock(num_channels, heads=transformer_heads,
                                 ffn_mult=_tb_ffn_mult(i),
                                 board_h=self.BOARD_H, board_w=self.BOARD_W,
                                 qkv_bias=qkv_bias, use_rmsnorm=use_rmsnorm,
                                 qk_norm=qk_norm, swiglu=swiglu,
                                 value_residual=value_residual,
                                 hyper_streams=hyper_streams,
                                 gated_attention=gated_attention,
                                 dca_num_layers=(min(dca_k + 2, i + 1) if dca_k > 0 else 0),
                                 kv_heads=kv_heads,
                                 canon_layers=canon_layers,
                                 los_bias=los_bias,
                                 smolgen=(Smolgen(num_channels, transformer_heads,
                                                  self.BOARD_H * self.BOARD_W,
                                                  self.smolgen_shared,
                                                  gen=smolgen_dim,
                                                  use_rmsnorm=use_rmsnorm,
                                                  mode=smolgen_mode,
                                                  board_h=self.BOARD_H,
                                                  board_w=self.BOARD_W)
                                          if smolgen_dim > 0 else None))
                for i in range(n_unique_tb)
            ])
            if loop_blocks > 0:
                n_loops = num_transformer_blocks // loop_blocks
                self.register_buffer("loop_total_steps", torch.tensor(num_transformer_blocks, dtype=torch.long))
                self.loop_step_embed = nn.Parameter(torch.zeros(n_loops, 1, 1, num_channels))
                self.loop_in_gate = nn.Parameter(torch.zeros(n_loops, 1, 1, num_channels))
            if interleave_conv:
                self.register_buffer("interleave_conv_flag", torch.tensor(1, dtype=torch.int8))
            if early_exit_layer > 0:
                self.register_buffer("early_exit_idx", torch.tensor(early_exit_layer, dtype=torch.long))
                self.early_policy_head = AttentionPolicyHead(
                    num_channels, board_h=self.BOARD_H, board_w=self.BOARD_W)
                self.early_value_head = AttentionValueHead(
                    num_channels, v_hid=256, use_rmsnorm=use_rmsnorm)
            if dca_k > 0:
                self.register_buffer("dca_arch_k", torch.tensor(dca_k, dtype=torch.long))
                self.dca_final_grn = GRNv3(
                    num_channels, min(dca_k + 2, num_transformer_blocks + 1), outputs=1)
            if hyper_streams > 0:
                # Final aggregation of the widened residual back to one stream.
                self.hc_out = nn.Parameter(torch.zeros(hyper_streams))
            # Register tokens (Darcet 2023): learnable non-square scratch
            # tokens, dropped before the tokens go back to (B, C, H, W).
            if num_registers > 0:
                self.registers = nn.Parameter(
                    torch.zeros(1, num_registers, num_channels))
                nn.init.normal_(self.registers, std=0.02)
        else:
            self.transformer_blocks = nn.ModuleList([])

        # ── Policy head ──────────────────────────────────────────────────────────
        # POLICY_SIZE logits. Three variants: bilinear attn_policy, dense
        # restricted_policy (reachable rows only), or the dense default below.
        # Dense bottleneck: Linear(C*80, 7000) has rank ≤ C*80, so 8 channels
        # (640 features) capped the policy at rank 640; 32 channels (2560
        # features) improved tactical sharpness. Cost: 17.9M vs 4.5M parameters.
        if attn_policy:
            self.policy_head = AttentionPolicyHead(
                num_channels, board_h=self.BOARD_H, board_w=self.BOARD_W)
        else:
            self.policy_head = (
                RestrictedPolicyHead(num_channels, self.BOARD_H, self.BOARD_W)
                if restricted_policy else
                nn.Sequential(
                    nn.Conv2d(num_channels, POLICY_HEAD_CHANNELS, kernel_size=1, bias=False),
                    nn.GroupNorm(_gn_groups(POLICY_HEAD_CHANNELS), POLICY_HEAD_CHANNELS),
                    nn.Mish(inplace=True),
                    nn.Flatten(),
                    nn.Linear(POLICY_HEAD_CHANNELS * self.BOARD_H * self.BOARD_W, POLICY_SIZE),
                ))

        # ── Value head (WDL) ─────────────────────────────────────────────────────
        # Outputs 3 logits: [Win, Draw, Loss].
        # Q = P(Win) - P(Loss) is computed in inference(). WDL + cross-entropy
        # separates "sharp" from "dead draw" and trains more stably than a
        # scalar tanh with MSE.
        v_ch, v_hid = (32, 512) if wide_value else (8, 256)
        if attn_value_head:
            self.value_head = AttentionValueHead(
                num_channels, v_hid=v_hid, use_rmsnorm=use_rmsnorm)
        else:
            self.value_head = nn.Sequential(
                nn.Conv2d(num_channels, v_ch, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups(v_ch), v_ch),
                nn.Mish(inplace=True),
                nn.Flatten(),
                nn.Linear(v_ch * self.BOARD_H * self.BOARD_W, v_hid),
                nn.Mish(inplace=True),
                nn.Linear(v_hid, 3),   # [Win, Draw, Loss] logits
            )

        # ── Moves-Left Head (LC0 MLH) ─────────────────────────────────────────────
        # Remaining half-moves / MLH_PLY_NORM; MCTS uses it to prefer shorter
        # wins / longer losses.
        if enable_mlh:
            self.mlh_head = nn.Sequential(
                nn.Conv2d(num_channels, 4, kernel_size=1, bias=False),
                nn.GroupNorm(_gn_groups(4), 4),
                nn.Mish(inplace=True),
                nn.Flatten(),
                nn.Linear(4 * self.BOARD_H * self.BOARD_W, 64),
                nn.Mish(inplace=True),
                nn.Linear(64, 1),  # raw output, sigmoid applied in inference()
            )

        # ── Future Move Head (LC0 BT4 "future heads" inspired) ───────────────────
        # Predicts OUR next move — the one played two half-moves later
        # (k+2: same side, same canonical policy-index orientation).
        # Auxiliary task, training only; not used at inference.
        if enable_future:
            # Same head type as the policy head.
            if attn_policy:
                self.future_head = AttentionPolicyHead(
                    num_channels, board_h=self.BOARD_H, board_w=self.BOARD_W)
            else:
                self.future_head = (
                    RestrictedPolicyHead(num_channels, self.BOARD_H, self.BOARD_W)
                    if restricted_policy else
                    nn.Sequential(
                        nn.Conv2d(num_channels, POLICY_HEAD_CHANNELS, kernel_size=1, bias=False),
                        nn.GroupNorm(_gn_groups(POLICY_HEAD_CHANNELS), POLICY_HEAD_CHANNELS),
                        nn.Mish(inplace=True),
                        nn.Flatten(),
                        nn.Linear(POLICY_HEAD_CHANNELS * self.BOARD_H * self.BOARD_W, POLICY_SIZE),
                    ))

        # Absolute position on the token stream (attention only has a RELATIVE
        # bias). 80*C parameters. Applied only when transformer blocks exist.
        if abs_pos_embed:
            self.pos_embed = nn.Parameter(
                torch.zeros(1, self.BOARD_H * self.BOARD_W, num_channels))
            nn.init.normal_(self.pos_embed, std=0.02)

        if enable_attack_head:
            self.attack_head = nn.Conv2d(num_channels, 2, kernel_size=1)
        if enable_hl_gauss_value:
            self.hl_gauss_head = nn.Sequential(
                nn.Linear(num_channels, max(16, num_channels // 2)),
                nn.Mish(inplace=True),
                nn.Linear(max(16, num_channels // 2), 21),
            )
        if enable_q_head:
            self.q_head = AttentionPolicyHead(
                num_channels, d_head=64, d_promo=32,
                board_h=self.BOARD_H, board_w=self.BOARD_W)
        if enable_optimistic_policy:
            self.opt_policy_head = AttentionPolicyHead(
                num_channels, board_h=self.BOARD_H, board_w=self.BOARD_W)
        if enable_value_error_head:
            self.value_error_head = nn.Sequential(
                nn.Linear(num_channels, 64),
                nn.Mish(inplace=True),
                nn.Linear(64, 1),
            )
        if enable_mtp:
            self.mtp_head = MultiPlyHead(
                num_channels, board_h=self.BOARD_H, board_w=self.BOARD_W,
                use_rmsnorm=use_rmsnorm,
            )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

        # Policy head: near-uniform start. Small gain on the last Linear, or
        # on the q/k projections for the bilinear head (scale enters twice).
        self._init_policy_like(self.policy_head)

        # Value head final Linear: gain=0.01 → logits ≈ 0 → WDL starts at 1/3 each.
        value_linear = self.value_head.fc2 if isinstance(self.value_head, AttentionValueHead) else list(self.value_head.children())[-1]
        if isinstance(value_linear, nn.Linear):
            nn.init.xavier_uniform_(value_linear.weight, gain=0.01)
            nn.init.zeros_(value_linear.bias)

        # MLH final Linear: output ≈ 0 → sigmoid(0)=0.5 → starts at MLH_PLY_NORM/2 = 100 ply.
        if self.enable_mlh:
            mlh_linear = list(self.mlh_head.children())[-1]
            if isinstance(mlh_linear, nn.Linear):
                nn.init.xavier_uniform_(mlh_linear.weight, gain=0.01)
                nn.init.zeros_(mlh_linear.bias)

        # Future head: same treatment as the policy head.
        if self.enable_future:
            self._init_policy_like(self.future_head)

        # _init_weights() above deliberately covers every Linear; restore the
        # zero-init contract after that generic pass.
        if hasattr(self, "smolgen_shared"):
            nn.init.zeros_(self.smolgen_shared.weight)

        if self.gated_attention:
            # Start close to the un-gated network, then let the gate move.
            for block in self.transformer_blocks:
                gate = block.attn.attn_output_gate
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, 4.0)

        if self.dca_k > 0:
            # The generic Linear pass above must not destroy the small gate init.
            for block in self.transformer_blocks:
                nn.init.normal_(block.dca_grn.proj.weight, std=1e-3)
            nn.init.normal_(self.dca_final_grn.proj.weight, std=1e-3)

        for block in self.res_blocks:
            if block.global_mix is not None:
                nn.init.zeros_(block.global_mix.expand.weight)
                nn.init.zeros_(block.global_mix.expand.bias)
            if self.res_branch_zero_init:
                norm = block.bn_expand if isinstance(block, BottleneckResBlock) else block.bn2
                nn.init.zeros_(norm.weight)
                nn.init.zeros_(norm.bias)

        if self.ray_scan:
            for rb in self.ray_blocks:
                nn.init.constant_(rb.gate_proj.bias, 1.0)
                nn.init.zeros_(rb.out_proj.weight)
                nn.init.zeros_(rb.out_proj.bias)

        if self.early_exit_layer > 0:
            self._init_policy_like(self.early_policy_head)
            nn.init.xavier_uniform_(self.early_value_head.fc2.weight, gain=0.01)
            nn.init.zeros_(self.early_value_head.fc2.bias)

        if self.enable_q_head:
            self._init_policy_like(self.q_head)

        if self.enable_hl_gauss_value:
            last_hl = self.hl_gauss_head[-1]
            nn.init.xavier_uniform_(last_hl.weight, gain=0.01)
            nn.init.zeros_(last_hl.bias)

        if self.canon_layers and self.num_transformer_blocks > 0:
            for block in self.transformer_blocks:
                nn.init.zeros_(block.canon_attn.conv.weight)
                nn.init.zeros_(block.canon_attn.conv.bias)
                nn.init.zeros_(block.canon_ffn.conv.weight)
                nn.init.zeros_(block.canon_ffn.conv.bias)

        if self.los_bias and self.num_transformer_blocks > 0:
            for block in self.transformer_blocks:
                nn.init.zeros_(block.attn.los_bias_weight)

        if self.enable_optimistic_policy:
            for lin in (self.opt_policy_head.q_proj, self.opt_policy_head.promo_q):
                nn.init.xavier_uniform_(lin.weight, gain=0.1)
                nn.init.zeros_(lin.bias)
            for lin in (self.opt_policy_head.k_proj, self.opt_policy_head.promo_k):
                nn.init.zeros_(lin.weight)
                nn.init.zeros_(lin.bias)

        if self.enable_value_error_head:
            nn.init.zeros_(self.value_error_head[-1].weight)
            nn.init.constant_(self.value_error_head[-1].bias, -2.0)

        if self.enable_mtp:
            self._init_policy_like(self.mtp_head.head1)
            self._init_policy_like(self.mtp_head.head2)
            for step in (self.mtp_head.step1, self.mtp_head.step2):
                nn.init.zeros_(step.in_proj.weight)
                with torch.no_grad():
                    step.in_proj.weight[:, :self.num_channels].copy_(
                        torch.eye(self.num_channels))
                nn.init.zeros_(step.dw_conv.weight)
                nn.init.zeros_(step.dw_conv.bias)
                nn.init.zeros_(step.ffn.w_out.weight)
                nn.init.zeros_(step.ffn.w_out.bias)

    @staticmethod
    def _init_policy_like(head):
        if isinstance(head, AttentionPolicyHead):
            for lin in (head.q_proj, head.k_proj, head.promo_q, head.promo_k):
                nn.init.xavier_uniform_(lin.weight, gain=0.1)
                nn.init.zeros_(lin.bias)
            return
        last = list(head.children())[-1]
        if isinstance(last, nn.Linear):
            nn.init.xavier_uniform_(last.weight, gain=0.01)
            nn.init.zeros_(last.bias)

    def _forward_dca(self, tokens: torch.Tensor,
                     los_maps: torch.Tensor = None) -> torch.Tensor:
        first = tokens
        recent = []
        pooled = None
        for block in self.transformer_blocks:
            parts = [first]
            if pooled is not None:
                parts.append(pooled)
            parts.extend(recent)
            out = block.forward_dca(torch.stack(parts), los_maps=los_maps)
            if len(recent) < self.dca_k:
                recent.append(out)
            else:
                old = recent[0]
                pooled = old if pooled is None else pooled + old
                recent = recent[1:] + [out]
        parts = [first]
        if pooled is not None:
            parts.append(pooled)
        parts.extend(recent)
        return self.dca_final_grn(torch.stack(parts))[0]

    def _apply_ray_block(self, rb: nn.Module, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        tok = rb(x.flatten(2).transpose(1, 2).contiguous())
        return tok.transpose(1, 2).contiguous().view(B, C, H, W)

    def _forward_interleaved(self, x: torch.Tensor,
                             los_maps: torch.Tensor = None):
        B, C, H, W = x.shape
        R = len(self.res_blocks)
        T = len(self.transformer_blocks)
        schedule = []
        ri = ti = 0
        for _ in range(R + T):
            if ri < R and (ti == T or (ri + 1) * T <= (ti + 1) * R):
                schedule.append(("res", ri))
                ri += 1
            else:
                schedule.append(("tb", ti))
                ti += 1
        tokens = None
        in_tokens = False
        added_pos = False
        v_first = None
        n_reg = self.num_registers
        mid_res = R // 2 - 1
        for kind, idx in schedule:
            if kind == "res":
                if in_tokens:
                    tok_board = tokens[:, n_reg:] if n_reg > 0 else tokens
                    x = tok_board.contiguous().transpose(1, 2).contiguous().view(B, C, H, W)
                    in_tokens = False
                x = self.res_blocks[idx](x)
                if self.ray_scan:
                    if R >= 2 and idx == mid_res:
                        x = self._apply_ray_block(self.ray_blocks[0], x)
                    elif idx == R - 1:
                        x = self._apply_ray_block(self.ray_blocks[1], x)
            else:
                if not in_tokens:
                    board_tok = x.flatten(2).transpose(1, 2).contiguous()
                    if not added_pos and self.abs_pos_embed:
                        board_tok = board_tok + self.pos_embed
                        added_pos = True
                    if n_reg > 0:
                        reg_tok = self.registers.expand(B, -1, -1) if tokens is None else tokens[:, :n_reg]
                        tokens = torch.cat([reg_tok, board_tok], dim=1)
                    else:
                        tokens = board_tok
                    in_tokens = True
                tokens, v = self.transformer_blocks[idx](tokens, v_first, los_maps=los_maps)
                if v_first is None:
                    v_first = v
        if in_tokens:
            if n_reg > 0:
                tokens = tokens[:, n_reg:]
            tokens = tokens.contiguous()
            x = tokens.transpose(1, 2).contiguous().view(B, C, H, W)
        return x, tokens

    def _forward_impl(self, x: torch.Tensor, exit_early: bool = False,
                      return_aux: bool = False, return_value_err: bool = False,
                      return_q_move: bool = False):
        los_maps = (
            self.los_encoder(x, x.dtype)
            if (self.los_bias and len(self.transformer_blocks) > 0)
            else None
        )
        # Optional piece embedding: project the 16 current-position piece planes
        # per-square to piece_embed_dim and concatenate with the raw input.
        if self.piece_embed_dim > 0:
            pieces = x[:, :16].permute(0, 2, 3, 1).contiguous()
            emb = self.piece_embed(pieces)
            emb = emb.permute(0, 3, 1, 2).contiguous()
            x = torch.cat([x, emb], dim=1)

        x = self.input_conv(x)
        aux = {} if return_aux else None

        if self.interleave_conv:
            x, tokens = self._forward_interleaved(x, los_maps=los_maps)
        else:
            n_res = len(self.res_blocks)
            if self.ray_scan and n_res < 2:
                x = self._apply_ray_block(self.ray_blocks[0], x)
            for idx_r, block in enumerate(self.res_blocks):
                x = block(x)
                if self.ray_scan and n_res >= 2 and idx_r == (n_res // 2 - 1):
                    x = self._apply_ray_block(self.ray_blocks[0], x)

            B, C, H, W = x.shape
            tokens = None
            if len(self.transformer_blocks) > 0:
                tokens = x.flatten(2).transpose(1, 2).contiguous()
                if self.ray_scan:
                    tokens = self.ray_blocks[1](tokens)
                if self.abs_pos_embed:
                    tokens = tokens + self.pos_embed
                n_reg = self.num_registers
                if n_reg > 0:
                    tokens = torch.cat([self.registers.expand(B, -1, -1), tokens], dim=1)
                if self.dca_k > 0:
                    tokens = self._forward_dca(tokens, los_maps=los_maps)
                else:
                    if self.hyper_streams > 0:
                        tokens = tokens.unsqueeze(2).expand(
                            -1, -1, self.hyper_streams, -1).contiguous()
                    v_first = None
                    if self.loop_blocks > 0:
                        n_loops = self.num_transformer_blocks // self.loop_blocks
                        x0 = tokens
                        step_idx = 0
                        for loop_i in range(n_loops):
                            tokens = tokens + self.loop_step_embed[loop_i] + self.loop_in_gate[loop_i] * x0
                            for tb in self.transformer_blocks:
                                tokens, v = tb(tokens, v_first, los_maps=los_maps)
                                if v_first is None:
                                    v_first = v
                                step_idx += 1
                                if self.early_exit_layer > 0 and step_idx == self.early_exit_layer:
                                    tok_e = (tokens[:, n_reg:] if n_reg > 0 else tokens).contiguous()
                                    if exit_early:
                                        return self.early_policy_head(tok_e), self.early_value_head(tok_e), None, None
                                    if return_aux:
                                        aux["early_policy"] = self.early_policy_head(tok_e)
                                        aux["early_wdl"] = self.early_value_head(tok_e)
                    else:
                        for idx_tb, tb in enumerate(self.transformer_blocks):
                            tokens, v = tb(tokens, v_first, los_maps=los_maps)
                            if v_first is None:
                                v_first = v
                            if self.early_exit_layer > 0 and (idx_tb + 1) == self.early_exit_layer:
                                tok_e = (tokens[:, n_reg:] if n_reg > 0 else tokens).contiguous()
                                if exit_early:
                                    return self.early_policy_head(tok_e), self.early_value_head(tok_e), None, None
                                if return_aux:
                                    aux["early_policy"] = self.early_policy_head(tok_e)
                                    aux["early_wdl"] = self.early_value_head(tok_e)
                    if self.hyper_streams > 0:
                        w = torch.softmax(self.hc_out, dim=0).view(1, 1, -1, 1)
                        tokens = (tokens * w).sum(dim=2)
                if n_reg > 0:
                    tokens = tokens[:, n_reg:]
                tokens = tokens.contiguous()
                x = tokens.transpose(1, 2).contiguous().view(B, C, H, W)
            elif self.ray_scan:
                x = self._apply_ray_block(self.ray_blocks[1], x)

        if (self.attn_policy or self.attn_value_head or self.enable_q_head
                or self.enable_optimistic_policy or (return_aux and self.enable_mtp)) and tokens is None:
            tokens = x.flatten(2).transpose(1, 2).contiguous()

        base_policy = self.policy_head(tokens if self.attn_policy else x)
        opt_delta = None
        if self.enable_optimistic_policy and (return_aux or (not self.training and self.policy_optimism != 0.0)):
            opt_delta = self.opt_policy_head(tokens)
        policy = (
            base_policy + self.policy_optimism * opt_delta
            if (opt_delta is not None and not self.training and self.policy_optimism != 0.0)
            else base_policy
        )
        wdl_logits = self.value_head(tokens if self.attn_value_head else x)
        mlh_raw = self.mlh_head(x) if self.enable_mlh else None
        if self.enable_future and self.training:
            future = self.future_head(tokens if self.attn_policy else x)
        else:
            future = None
        if not return_aux:
            if return_q_move:
                verr = (self.value_error_head(x.mean(dim=(2, 3)))
                        if (return_value_err and self.enable_value_error_head) else None)
                qm = self.q_head(tokens) if self.enable_q_head else None
                return policy, wdl_logits, mlh_raw, future, {"q_move": qm, "value_err": verr}
            if return_value_err:
                verr = (self.value_error_head(x.mean(dim=(2, 3)))
                        if self.enable_value_error_head else None)
                return policy, wdl_logits, mlh_raw, future, verr
            return policy, wdl_logits, mlh_raw, future
        if self.enable_attack_head:
            aux["attack"] = self.attack_head(x)
        if self.enable_hl_gauss_value:
            aux["hl_gauss"] = self.hl_gauss_head(x.mean(dim=(2, 3)))
        if self.enable_q_head:
            aux["q_move"] = self.q_head(tokens)
        if self.enable_optimistic_policy and opt_delta is not None:
            aux["opt_policy"] = base_policy + opt_delta
        if self.enable_value_error_head:
            aux["value_err"] = self.value_error_head(x.mean(dim=(2, 3)))
        if self.enable_mtp:
            aux["mtp_tokens"] = tokens
        return policy, wdl_logits, mlh_raw, future, aux

    def forward(self, x: torch.Tensor, exit_early: bool = False,
                return_aux: bool = False, return_value_err: bool = False,
                return_q_move: bool = False):
        """
        Args:
            x: (batch, 139, 8, 10) float tensor (8 history × 17 + 3 meta)
        Returns:
            policy_logits: (batch, 7000)  — raw logits
            wdl_logits:    (batch, 3)     — [Win, Draw, Loss] raw logits
            mlh_raw:       (batch, 1)     — raw, sigmoid applied in inference (None if enable_mlh=False)
            future_logits: (batch, 7000)  — training-mode raw logits for move at k+2
                            (None if enable_future=False or the net is in eval mode)
        """
        return self._forward_impl(
            x, exit_early=exit_early, return_aux=return_aux,
            return_value_err=return_value_err, return_q_move=return_q_move,
        )

    def forward_with_aux(self, x: torch.Tensor):
        """Training forward returning (policy, wdl_logits, mlh_raw, future, aux_dict)."""
        return self.forward(x, exit_early=False, return_aux=True)

    def inference(self, x: torch.Tensor):
        """
        For MCTS: returns (policy_softmax, Q, D, M).
          Q = P(Win) - P(Loss) ∈ [-1, 1]
          D = P(Draw) ∈ [0, 1]
          M = sigmoid(mlh_raw) ∈ [0, 1] — normalized remaining half-moves
              (multiply by MLH_PLY_NORM for PLY).
              If MLH is disabled → zeros.
        The future head is not used at inference (training-only auxiliary signal).
        """
        logits, wdl_logits, mlh_raw, _ = self(x)
        wdl = F.softmax(wdl_logits, dim=1)
        q   = (wdl[:, 0] - wdl[:, 2]).unsqueeze(1)
        d   = wdl[:, 1].unsqueeze(1)
        if mlh_raw is not None:
            m = torch.sigmoid(mlh_raw)
        else:
            m = torch.zeros_like(q)
        return F.softmax(logits, dim=1), q, d, m


def describe_arch(net) -> str:
    """One-line architecture summary shared by all tools that load a checkpoint.

    Trunk shape and parameter count always, then only the knobs that differ
    from the defaults. Kept in one place so a new flag cannot go missing from
    some tool's own string.
    """
    opts = []
    for name, attr, default in (
        ("attn-policy", "attn_policy", False),
        ("gated-attention", "gated_attention", False),
        ("smolgen", "smolgen_dim", 0),
        ("qk-norm", "qk_norm", False),
        ("swiglu", "swiglu", False),
        ("value-residual", "value_residual", False),
        ("rmsnorm", "use_rmsnorm", False),
        ("no-qkv-bias", "qkv_bias", True),
        ("no-mlh", "enable_mlh", True),
        ("no-future", "enable_future", True),
        ("restricted-policy", "restricted_policy", False),
        ("abs-pos", "abs_pos_embed", False),
        ("wide-value", "wide_value", False),
        ("ray-scan", "ray_scan", False),
        ("attn-value", "attn_value_head", False),
        ("interleave", "interleave_conv", False),
        ("attack-head", "enable_attack_head", False),
        ("hl-gauss", "enable_hl_gauss_value", False),
        ("q-head", "enable_q_head", False),
        ("canon", "canon_layers", False),
        ("opt-policy", "enable_optimistic_policy", False),
        ("val-err", "enable_value_error_head", False),
        ("mtp", "enable_mtp", False),
        ("los-bias", "los_bias", False),
    ):
        if getattr(net, attr, default) != default:
            opts.append(name)
    if getattr(net, "smolgen_mode", "dense") != "dense":
        opts.append(f"smolgen-{net.smolgen_mode}")
    if getattr(net, "kv_heads", 0):
        opts.append(f"gqa={net.kv_heads}")
    if getattr(net, "ffn_mult_schedule", ""):
        opts.append(f"ffn-{net.ffn_mult_schedule}")
    if getattr(net, "loop_blocks", 0):
        opts.append(f"loop={net.loop_blocks}")
    if getattr(net, "early_exit_layer", 0):
        opts.append(f"early-exit={net.early_exit_layer}")
    if getattr(net, "ffn_mult", 2) != 2:
        opts.append(f"ffn×{net.ffn_mult}")
    for name, attr in (("registers", "num_registers"),
                       ("hyper-streams", "hyper_streams"),
                       ("dca-k", "dca_k"),
                       ("piece-embed", "piece_embed_dim"),
                       ("global-pool", "global_pool_interval")):
        v = getattr(net, attr, 0)
        if v:
            opts.append(f"{name}={v}")
    if getattr(net, "res_block_type", "default") != "default":
        opts.append(getattr(net, "res_block_type"))
    if getattr(net, "res_branch_zero_init", False):
        opts.append("res-zero-init")
    n = sum(p.numel() for p in net.parameters())
    tb = (f" + {net.num_transformer_blocks}tb({net.transformer_heads}h)"
          if net.num_transformer_blocks else " (без трансформера)")
    return (f"{net.num_channels}ch × {net.num_res_blocks}bl{tb} · "
            f"{n / 1e6:.1f}M параметров · "
            + (", ".join(opts) if opts else "все флаги по умолчанию"))


def build_net_from_state_dict(raw_sd: dict):
    """Inspect a checkpoint's state_dict and reconstruct CapablancaNet with the
    exact architecture that produced those weights — channels, residual blocks,
    transformer blocks, attention heads, plus mlh / future toggles.

    Returns (net, sd) where sd has had any incompatible-shape entries dropped,
    so the caller can `net.load_state_dict(sd, strict=False)`. Avoids scripts
    hardcoding ch×bl and silently skipping unfamiliar weights via strict=False."""
    sd = {k.replace("_orig_mod.", "").replace("module.", ""): v
          for k, v in raw_sd.items()}
    stem_key = next((k for k in sd if ("input_conv" in k or "input_block" in k)
                     and k.endswith(".weight") and "bn" not in k
                     and "bias" not in k), None)
    ch = sd[stem_key].shape[0] if stem_key else 128
    bl = sum(1 for k in sd if "res_blocks" in k and k.endswith("conv1.weight"))
    tb_unique = len({k.split(".")[1] for k in sd if k.startswith("transformer_blocks.")})
    if "loop_total_steps" in sd:
        tb = int(sd["loop_total_steps"].item())
        loop_blocks = tb_unique
    else:
        tb = tb_unique
        loop_blocks = 0
    rpb = sd.get("transformer_blocks.0.attn.rpb.bias_table")
    heads = rpb.shape[0] if rpb is not None else 8
    enable_mlh    = any(k.startswith("mlh_head.")    for k in sd)
    enable_future = any(k.startswith("future_head.") for k in sd)
    # BT5 trim, from the saved weights: no attn.qkv.bias → qkv_bias=False;
    # ln1 without `.bias` → use_rmsnorm; `piece_embed.weight` → piece embedding.
    qkv_bias = ("transformer_blocks.0.attn.qkv.bias" in sd) if tb > 0 else True
    use_rmsnorm = (tb > 0
                   and "transformer_blocks.0.ln1.weight" in sd
                   and "transformer_blocks.0.ln1.bias" not in sd)
    piece_embed_w = sd.get("piece_embed.weight")
    piece_embed_dim = piece_embed_w.shape[0] if piece_embed_w is not None else 0
    # Modern-stack toggles, detected from tensor names:
    #   attn policy → policy_head.q_proj (not policy_head.4); QK-norm → attn.q_norm;
    #   SwiGLU → ffn.w_in/w_out (not ffn.0/2); registers → `registers`, (1, N, C)
    attn_policy = "policy_head.q_proj.weight" in sd
    qk_norm = "transformer_blocks.0.attn.q_norm.weight" in sd
    gated_attention = "transformer_blocks.0.attn.attn_output_gate.weight" in sd
    swiglu = "transformer_blocks.0.ffn.w_in.weight" in sd
    reg = sd.get("registers")
    num_registers = reg.shape[1] if reg is not None else 0
    value_residual = "transformer_blocks.0.attn.value_res_lambda" in sd
    hc = sd.get("transformer_blocks.0.hc_attn.pre")
    hyper_streams = hc.shape[0] if hc is not None else 0
    dca_k = int(sd["dca_arch_k"].item()) if "dca_arch_k" in sd else 0
    restricted_policy = "policy_head.fc.weight" in sd
    res_block_type = "bottleneck" if "res_blocks.0.reduce.net.0.weight" in sd else "default"
    pool_indices = [int(k.split(".")[1]) for k in sd
                    if k.startswith("res_blocks.") and ".global_mix." in k]
    global_pool_interval = min(pool_indices) + 1 if pool_indices else 0
    sg = sd.get("smolgen_shared.weight")
    smolgen_dim = sg.shape[1] if sg is not None else 0
    if sg is not None:
        if sg.shape[0] == len(reachable_normal_pairs()):
            smolgen_mode = "reachable"
        elif sg.shape[0] == 2 * 80 * 16:
            smolgen_mode = "lowrank"
        else:
            smolgen_mode = "dense"
    else:
        smolgen_mode = "dense"
    abs_pos_embed = "pos_embed" in sd
    attn_value_head = "value_head.queries" in sd
    if attn_value_head:
        vh_fc = sd.get("value_head.fc1.weight")
        wide_value = vh_fc is not None and vh_fc.shape[0] == 512
    else:
        vw = sd.get("value_head.4.weight")
        wide_value = vw is not None and vw.shape[0] == 512
    qkv_w = sd.get("transformer_blocks.0.attn.qkv.weight")
    if qkv_w is not None and qkv_w.shape[0] != 3 * ch:
        hd = max(1, ch // heads)
        kv_heads = max(1, (qkv_w.shape[0] - ch) // (2 * hd))
    else:
        kv_heads = 0

    def _infer_ffn_mult(block_i: int) -> int:
        f_w = sd.get(f"transformer_blocks.{block_i}.ffn.w_in.weight")
        if f_w is not None:
            return max(1, round(f_w.shape[0] / 2 * 3 / (2 * ch)))
        f_w = sd.get(f"transformer_blocks.{block_i}.ffn.0.weight")
        return max(1, f_w.shape[0] // ch) if f_w is not None else 2

    if tb_unique >= 2:
        m0 = _infer_ffn_mult(0)
        mlast = _infer_ffn_mult(tb_unique - 1)
        ffn_mult = mlast
        ffn_mult_schedule = "pyramid" if m0 < mlast else ""
    else:
        ffn_mult = _infer_ffn_mult(0)
        ffn_mult_schedule = ""
    ray_scan = "ray_blocks.0.out_proj.weight" in sd
    interleave_conv = "interleave_conv_flag" in sd
    early_exit_layer = int(sd["early_exit_idx"].item()) if "early_exit_idx" in sd else 0
    enable_attack_head = "attack_head.weight" in sd
    enable_hl_gauss_value = "hl_gauss_head.0.weight" in sd
    enable_q_head = "q_head.q_proj.weight" in sd
    canon_layers = "transformer_blocks.0.canon_attn.conv.weight" in sd
    enable_optimistic_policy = "opt_policy_head.q_proj.weight" in sd
    enable_value_error_head = "value_error_head.0.weight" in sd
    enable_mtp = "mtp_head.head1.q_proj.weight" in sd
    los_bias = "transformer_blocks.0.attn.los_bias_weight" in sd
    net = CapablancaNet(smolgen_dim=smolgen_dim,
                        num_channels=ch, num_res_blocks=bl,
                        num_transformer_blocks=tb, transformer_heads=heads,
                        enable_mlh=enable_mlh, enable_future=enable_future,
                        qkv_bias=qkv_bias, use_rmsnorm=use_rmsnorm,
                        piece_embed_dim=piece_embed_dim,
                        qk_norm=qk_norm, swiglu=swiglu,
                        gated_attention=gated_attention,
                        attn_policy=attn_policy, num_registers=num_registers,
                        value_residual=value_residual,
                        hyper_streams=hyper_streams,
                        dca_k=dca_k,
                        restricted_policy=restricted_policy,
                        abs_pos_embed=abs_pos_embed,
                        wide_value=wide_value, ffn_mult=ffn_mult,
                        res_block_type=res_block_type,
                        global_pool_interval=global_pool_interval,
                        smolgen_mode=smolgen_mode,
                        ray_scan=ray_scan,
                        attn_value_head=attn_value_head,
                        kv_heads=kv_heads,
                        ffn_mult_schedule=ffn_mult_schedule,
                        interleave_conv=interleave_conv,
                        loop_blocks=loop_blocks,
                        early_exit_layer=early_exit_layer,
                        enable_attack_head=enable_attack_head,
                        enable_hl_gauss_value=enable_hl_gauss_value,
                        enable_q_head=enable_q_head,
                        canon_layers=canon_layers,
                        enable_optimistic_policy=enable_optimistic_policy,
                        enable_value_error_head=enable_value_error_head,
                        enable_mtp=enable_mtp,
                        los_bias=los_bias)
    target = net.state_dict()
    # The arch is inferred FROM this state_dict, so drops should be ~empty; a
    # real drop is a mismatch to surface (those weights stay default-initialised).
    kept = {k: v for k, v in sd.items() if k in target and v.shape == target[k].shape}
    dropped = [k for k in sd if k not in kept]
    weighty = [k for k in dropped if k.endswith(".weight") or k.endswith(".bias")]
    if weighty:
        import warnings
        warnings.warn(
            f"build_net_from_state_dict: dropped {len(weighty)} weight tensor(s) "
            f"on shape/key mismatch — these stay default-initialised. "
            f"First few: {weighty[:5]}", stacklevel=2)
    return net, kept


def split_weights(path):
    """`ckpt.pth:ema` → (`ckpt.pth`, "ema"); without the suffix — the live weights.

    A suffix, not a flag: this way the live and EMA weights of ONE checkpoint can meet in
    a single match. The check is endswith, so a colon in a Windows path
    (`C:\\…`) does not get in the way."""
    for which in ("ema", "model"):
        if path.endswith(":" + which):
            return path[: -len(which) - 1], which
    return path, "model"


def pick_state_dict(ckpt, which="model"):
    """The weights dict from a checkpoint: live (`model`) or the EMA shadow (`ema`).

    The measurements and release 6.0 were made on live weights, although self-play from iter10
    plays EMA; the explicit choice lets them be compared."""
    if not isinstance(ckpt, dict) or ("model" not in ckpt and "ema" not in ckpt):
        if which == "ema":
            raise ValueError("в чекпоинте нет EMA — это голый state_dict")
        return ckpt
    if which not in ckpt:
        raise ValueError(f"в чекпоинте нет ключа {which!r}; есть: "
                         f"{[k for k in ('model', 'ema') if k in ckpt]}")
    return ckpt[which]
