# model.py — Neural network for Capablanca Chess (10×8 board)
# Architecture: AlphaZero-style residual network
# Input:  (batch, 139, 8, 10)  — 139 feature planes (8 history × 17 + 3 meta)
# Output: policy (batch, 7000), wdl (batch, 3) Win/Draw/Loss logits, plus
#         optional moves-left (batch, 1) and future-move (batch, 7000) heads

import hashlib
import json

import torch
import torch.nn as nn
import torch.nn.functional as F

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
                 gen: int = 128, compress: int = 16, use_rmsnorm: bool = False):
        super().__init__()
        self.heads, self.n_sq, self.gen = heads, n_sq, gen
        self.compress = nn.Linear(d_model, compress, bias=False)
        self.dense1 = nn.Linear(n_sq * compress, gen * 2, bias=False)
        self.ln1 = _make_norm(gen * 2, use_rmsnorm)
        self.dense2 = nn.Linear(gen * 2, heads * gen, bias=False)
        self.ln2 = _make_norm(heads * gen, use_rmsnorm)
        self.shared = shared          # nn.Linear(gen, n_sq*n_sq), shared by all blocks

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, S, D) — board squares only (registers do not go here).
        B = x.shape[0]
        y = self.compress(x[:, -self.n_sq:]).flatten(1)     # (B, n_sq*compress)
        y = F.silu(self.ln1(self.dense1(y)))
        y = F.silu(self.ln2(self.dense2(y)))                # (B, heads*gen)
        y = self.shared(y.view(B * self.heads, self.gen))   # (B*h, n_sq²)
        return y.view(B, self.heads, self.n_sq, self.n_sq)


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
                 gated_attention: bool = False):
        super().__init__()
        assert d_model % heads == 0, f"d_model={d_model} must be divisible by heads={heads}"
        self.heads = heads
        self.head_dim = d_model // heads
        self.qk_norm = qk_norm
        # No explicit scale stored: F.scaled_dot_product_attention applies its own
        # 1/sqrt(head_dim) internally, so a self.scale here would be dead/misleading.
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=qkv_bias)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rpb = RelativePositionBias(heads, board_h, board_w)
        self.smolgen = smolgen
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

    def forward(self, x: torch.Tensor, v_first: torch.Tensor = None):
        """Returns (out, v) — `v` is this block's value tensor so the stack can
        feed the FIRST block's values back into the later ones (ResFormer)."""
        # x: (B, S, D)
        B, S, D = x.shape
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        if self.value_residual and v_first is not None:
            # Value residual learning (ResFormer, arXiv:2410.17897): mix in the
            # first layer's values against "value-state drain" in deep layers.
            # Only V helps, not Q or K. lam = sigmoid(0) = 0.5 at init, so the
            # block does NOT start identical to a plain one.
            lam = torch.sigmoid(self.value_res_lambda)
            v = (1.0 - lam) * v + lam * v_first
        # Hand upward the mixed values in (B, S, D) form, before the head split.
        v_out = v
        return self._attend_heads(q, k, v, x), v_out

    def forward_qkv(self, q_input: torch.Tensor, k_input: torch.Tensor,
                    v_input: torch.Tensor) -> torch.Tensor:
        """Attention from independently depth-routed Q/K/V inputs.

        Inputs are already normalized. DCA uses this instead of applying one
        shared QKV projection to a single residual stream.
        """
        dim = q_input.shape[-1]
        bias = self.qkv.bias
        q = F.linear(q_input, self.qkv.weight[:dim], None if bias is None else bias[:dim])
        k = F.linear(k_input, self.qkv.weight[dim:2 * dim], None if bias is None else bias[dim:2 * dim])
        v = F.linear(v_input, self.qkv.weight[2 * dim:], None if bias is None else bias[2 * dim:])
        return self._attend_heads(q, k, v, q_input)

    def _attend_heads(self, q: torch.Tensor, k: torch.Tensor,
                      v: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        B, S, D = q.shape
        # (B, S, h, hd) → (B, h, S, hd)
        q = q.view(B, S, self.heads, self.head_dim).transpose(1, 2)
        k = k.view(B, S, self.heads, self.head_dim).transpose(1, 2)
        v = v.view(B, S, self.heads, self.head_dim).transpose(1, 2)
        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)
        # attn_mask is added to the scores before softmax, so RPB rides in as
        # an additive bias.
        bias = self.rpb().unsqueeze(0)                              # (1, h, 80, 80)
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
                 dca_num_layers: int = 0):
        super().__init__()
        # 0 = a plain residual; >0 = mHC with that many parallel streams.
        self.hyper_streams = hyper_streams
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
                                          gated_attention=gated_attention)
        self.ln2 = _make_norm(d_model, use_rmsnorm)
        self.ffn = SwiGLU(d_model, ffn_mult) if swiglu else nn.Sequential(
            nn.Linear(d_model, d_model * ffn_mult),
            nn.Mish(inplace=True),
            nn.Linear(d_model * ffn_mult, d_model),
        )

    def forward(self, x: torch.Tensor, v_first: torch.Tensor = None):
        if self.hyper_streams == 0:
            attn_out, v = self.attn(self.ln1(x), v_first)
            x = x + attn_out
            x = x + self.ffn(self.ln2(x))
            return x, v
        # x is the widened residual: (B, S, n, D)
        h = self.hc_attn.aggregate(x)
        attn_out, v = self.attn(self.ln1(h), v_first)
        x = self.hc_attn.scatter(x, attn_out)
        h = self.hc_ffn.aggregate(x)
        x = self.hc_ffn.scatter(x, self.ffn(self.ln2(h)))
        return x, v

    def forward_dca(self, layers: torch.Tensor) -> torch.Tensor:
        q_input, k_input, v_input = self.dca_grn(layers)
        attn_out = self.attn.forward_qkv(
            self.ln1(q_input), self.ln1(k_input), self.ln1(v_input))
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
                 board_h: int = 8, board_w: int = 10):
        super().__init__()
        self.board_h, self.board_w = board_h, board_w
        self.d_head, self.d_promo = d_head, d_promo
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

        # Canonical promotions: rank 6 → rank 7 (our pawns, after the flip).
        from_tok = tokens[:, (self.board_h - 2) * W: (self.board_h - 1) * W]   # (B, 10, C)
        to_tok   = tokens[:, (self.board_h - 1) * W: self.board_h * W]         # (B, 10, C)
        pq = self.promo_q(from_tok).view(B, W, self.N_PROMO, self.d_promo)
        pk = self.promo_k(to_tok)                                              # (B, 10, d)
        # → (B, from_file, to_file, promo); flattening gives
        #   f*60 + t*6 + p = (f*10 + t)*6 + p, matching the 6400+ layout.
        promo = torch.einsum('bfpd,btd->bftp', pq, pk) * (self.d_promo ** -0.5)
        promo = promo.flatten(1)                                  # (B, 600)
        return torch.cat([normal, promo], dim=1)                  # (B, 7000)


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
    out = []
    for f in range(n_sq):
        fr, fc = divmod(f, board_w)
        for t in range(n_sq):
            if f == t:
                continue
            dr, dc = divmod(t, board_w)[0] - fr, divmod(t, board_w)[1] - fc
            straight = dr == 0 or dc == 0 or abs(dr) == abs(dc)
            knight = (abs(dr), abs(dc)) in ((1, 2), (2, 1))
            if straight or knight:
                out.append(f * n_sq + t)
    for ff in range(board_w):
        for tf in range(board_w):
            if abs(ff - tf) <= 1:
                for pc in range(AttentionPolicyHead.N_PROMO):
                    out.append(n_sq * n_sq + (ff * board_w + tf)
                               * AttentionPolicyHead.N_PROMO + pc)
    return out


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
                 res_branch_zero_init: bool = False):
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

        # ── Transformer head with RPB (LC0 BT3+ inspired) ───────────────────────
        # Global attention: any two squares connect in one step (useful for
        # the Archbishop and Chancellor hybrid geometry). Per-block RPB is
        # 2280 parameters at 8 heads; Smolgen is optional (smolgen_dim).
        if num_transformer_blocks > 0:
            assert num_channels % transformer_heads == 0, \
                f"num_channels={num_channels} must be divisible by transformer_heads={transformer_heads}"
            # Smolgen projection (gen → 80×80) — the expensive part, one instance for
            # all blocks. Zero init: starts as if there were no smolgen.
            if smolgen_dim > 0:
                n_sq = self.BOARD_H * self.BOARD_W
                self.smolgen_shared = nn.Linear(smolgen_dim, n_sq * n_sq, bias=False)
                nn.init.zeros_(self.smolgen_shared.weight)
            self.transformer_blocks = nn.ModuleList([
                TransformerBlock(num_channels, heads=transformer_heads, ffn_mult=ffn_mult,
                                 board_h=self.BOARD_H, board_w=self.BOARD_W,
                                 qkv_bias=qkv_bias, use_rmsnorm=use_rmsnorm,
                                 qk_norm=qk_norm, swiglu=swiglu,
                                 value_residual=value_residual,
                                 hyper_streams=hyper_streams,
                                 gated_attention=gated_attention,
                                 dca_num_layers=(min(dca_k + 2, i + 1) if dca_k > 0 else 0),
                                 smolgen=(Smolgen(num_channels, transformer_heads,
                                                  self.BOARD_H * self.BOARD_W,
                                                  self.smolgen_shared,
                                                  gen=smolgen_dim,
                                                  use_rmsnorm=use_rmsnorm)
                                          if smolgen_dim > 0 else None))
                for i in range(num_transformer_blocks)
            ])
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
        value_linear = list(self.value_head.children())[-1]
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

    def _forward_dca(self, tokens: torch.Tensor) -> torch.Tensor:
        first = tokens
        recent = []
        pooled = None
        for block in self.transformer_blocks:
            parts = [first]
            if pooled is not None:
                parts.append(pooled)
            parts.extend(recent)
            out = block.forward_dca(torch.stack(parts))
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

    def forward(self, x: torch.Tensor):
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
        # Optional piece embedding: project the 16 current-position piece planes
        # per-square to piece_embed_dim and concatenate with the raw input.
        if self.piece_embed_dim > 0:
            # x is (B, 139, 8, 10). Take planes 0..15 (current our + their),
            # move to (B, 8, 10, 16), project to (B, 8, 10, E), put back.
            pieces = x[:, :16].permute(0, 2, 3, 1).contiguous()       # (B, 8, 10, 16)
            emb = self.piece_embed(pieces)                            # (B, 8, 10, E)
            emb = emb.permute(0, 3, 1, 2).contiguous()                # (B, E, 8, 10)
            x = torch.cat([x, emb], dim=1)                            # (B, 139+E, 8, 10)

        x = self.input_conv(x)
        for block in self.res_blocks:
            x = block(x)

        # Transformer "head": (B, C, 8, 10) → (B, 80, C) → blocks → back.
        B, C, H, W = x.shape
        tokens = None
        if len(self.transformer_blocks) > 0:
            tokens = x.flatten(2).transpose(1, 2).contiguous()  # (B, 80, C)
            if self.abs_pos_embed:
                tokens = tokens + self.pos_embed
            n_reg = self.num_registers
            if n_reg > 0:
                # Registers ride along through the blocks, then are dropped —
                # they exist only to give attention somewhere to park global
                # state that is not tied to a board square.
                tokens = torch.cat([self.registers.expand(B, -1, -1), tokens], dim=1)
            if self.dca_k > 0:
                tokens = self._forward_dca(tokens)
            else:
                if self.hyper_streams > 0:
                    # Widen: every stream starts as a copy, so the stack begins
                    # exactly equivalent to a single-stream residual.
                    tokens = tokens.unsqueeze(2).expand(
                        -1, -1, self.hyper_streams, -1).contiguous()
                v_first = None
                for tb in self.transformer_blocks:
                    # v_first stays the FIRST block's values for the whole stack —
                    # that is the point of ResFormer, not a running previous-layer V.
                    tokens, v = tb(tokens, v_first)
                    if v_first is None:
                        v_first = v
                if self.hyper_streams > 0:
                    w = torch.softmax(self.hc_out, dim=0).view(1, 1, -1, 1)
                    tokens = (tokens * w).sum(dim=2)
            if n_reg > 0:
                tokens = tokens[:, n_reg:]
            tokens = tokens.contiguous()
            x = tokens.transpose(1, 2).contiguous().view(B, C, H, W)

        if self.attn_policy and tokens is None:
            # Pure-ResNet trunk (no transformer blocks): the bilinear head still
            # wants per-square tokens, so read them straight off the feature map.
            tokens = x.flatten(2).transpose(1, 2).contiguous()

        policy     = self.policy_head(tokens if self.attn_policy else x)
        wdl_logits = self.value_head(x)
        mlh_raw    = self.mlh_head(x) if self.enable_mlh else None
        if self.enable_future and self.training:
            future = self.future_head(tokens if self.attn_policy else x)
        else:
            future = None
        return policy, wdl_logits, mlh_raw, future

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
    ):
        if getattr(net, attr, default) != default:
            opts.append(name)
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
    tb = len({k.split(".")[1] for k in sd if k.startswith("transformer_blocks.")})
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
    abs_pos_embed = "pos_embed" in sd
    vw = sd.get("value_head.4.weight")
    wide_value = vw is not None and vw.shape[0] == 512
    fw = sd.get("transformer_blocks.0.ffn.w_in.weight")
    if fw is not None:
        # SwiGLU: w_in = (2*hidden, d), hidden = d*mult*2/3
        ffn_mult = max(1, round(fw.shape[0] / 2 * 3 / (2 * ch)))
    else:
        # Plain FFN: ffn.0 = (d*mult, d).
        fw = sd.get("transformer_blocks.0.ffn.0.weight")
        ffn_mult = max(1, fw.shape[0] // ch) if fw is not None else 2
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
                         global_pool_interval=global_pool_interval)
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
