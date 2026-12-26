# mcts.py — thin Python driver for the Rust MCTS.
#
# The search tree lives in `capablanca_engine.RustMCTS`; this module only
# feeds it batched GPU inference (BF16 weights, pinned staging buffer,
# optional transposition cache) and owns the KLD early-exit bookkeeping.

import time
import numpy as np
import torch
from collections import OrderedDict
from typing import List, Optional

# NVIDIA optimizations (mirrors train.py settings — ensures they're active
# when imported from gui.py / game_stats.py, when train.py is not loaded).
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_float32_matmul_precision('high')
    except AttributeError:
        pass
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = True
    except AttributeError:
        pass

# torch.compile cache: bucket-padding intentionally keeps the number of unique
# batch sizes bounded. Default cache_size_limit=8 triggers fallback to eager —
# raise it so every bucket keeps its compiled CUDA graph.
try:
    import torch._dynamo
    torch._dynamo.config.cache_size_limit = 64
except (ImportError, AttributeError):
    pass


def _bucket_size(n: int, step: int, pow2: bool = True) -> int:
    """Round n up to a stable batch shape.

    pow2=True  (torch.compile path): multiples of `step` up to
               max(16*step, 512), multiples of that above. Strict powers of
               two could nearly double GPU work on big partial batches
               (2100 leaves → 4096); this keeps compile shapes bounded.
    pow2=False (eager path): next multiple of `step`. GPU throughput is
               linear in batch size (≈0.115 ms/leaf for the 384×15+4 net), so
               power-of-two padding is pure waste (up to ~1.8x)."""
    if pow2:
        if n <= step:
            return step
        small_grid = step
        coarse_grid = max(step * 16, 512)
        grid = small_grid if n <= coarse_grid else coarse_grid
        return ((n + grid - 1) // grid) * grid
    if n <= step:
        return step
    return ((n + step - 1) // step) * step

try:
    from capablanca_engine import RustMCTS as _RustMCTS
except ImportError as exc:  # the search tree lives in Rust — there is no fallback
    raise ImportError(
        "capablanca_engine not found. Build it with: maturin develop --release"
    ) from exc

# All sizes/reshapes derive from the network's constants.
from model import CapablancaNet, POLICY_SIZE
INPUT_PLANES = CapablancaNet.INPUT_PLANES   # 139 (8 history × 17 + 3 meta)
BOARD_H = CapablancaNet.BOARD_H              # 8
BOARD_W = CapablancaNet.BOARD_W              # 10
FLAT_SIZE = INPUT_PLANES * BOARD_H * BOARD_W # 11120

# parallel_sims = leaves per NN call per tree. What matters is the number of
# *sequential* PUCT rounds: ceil(simulations / parallel_sims). Virtual loss
# spreads one round's leaves over different children, so with few rounds the
# root visits go flat and the policy target degenerates to uniform. With ~41
# legal moves, `simulations 100 / parallel 32` is 4 rounds (~2.4 visits per
# root move); `--fast-simulations 50` at parallel 32 is 2 rounds, literally
# uniform. Keep simulations / parallel_sims >= 12.
#
# Low parallel_sims does not starve the GPU: 128 games x 8 parallel = 1024
# leaves per call already saturate the card (marginally faster than 4096).
# See docs/experiments/policy_target_collapse.md.
#
# Lowered 32 -> 8 on 2026-09-08 after a 40-iteration A/B from a common
# checkpoint: 300 games, parallel 8 scored 69.8% at a parallel-32 match search
# and 76.0% at a parallel-8 one (+146 / +200 Elo).
PARALLEL_SIMS = 8

# NN cache: a position is evaluated once. Key is the board hash passed in, or
# else the raw tensor bytes (FLAT_SIZE float32 ≈ 44KB). An entry holds the
# policy (POLICY_SIZE float32 ≈ 28KB) plus q/d/m: 50K entries ≈ 1.4GB.
NN_CACHE_DEFAULT_MAX = 50_000


class UltraFastMCTS:
    """
    Batched MCTS. Tree lives in Rust, Python handles only GPU inference.
    """

    def __init__(self, net: torch.nn.Module, device: torch.device,
                 c_puct: float = 1.745, batch_size: int = 256,
                 add_dirichlet: bool = True, parallel_sims: int = None,
                 nn_cache: bool = False, nn_cache_max: int = NN_CACHE_DEFAULT_MAX,
                 compile_mode: str = None, bf16_weights: bool = True,
                 kld_threshold: float = 0.0, kld_check_every: int = 4,
                 kld_min_sims_frac: float = 0.25,
                 contempt: float = 0.0, rep_search_perslot: bool = False,
                 rust_c_puct: float = None, trt_inference: bool = False,
                 rust_fpu: float = None, policy_temp: float = 1.0,
                 dirichlet_eps: float = None, disable_early_stop: bool = False,
                 forced_playouts_k: float = 0.0, rust_eval_cache_size: int = 0,
                 value_err_weight_power: float = 0.0, q_fpu_weight: float = 0.0,
                 cuda_engine: bool = False):
        # compile_mode: None, 'default', 'reduce-overhead', 'max-autotune'.
        # 'reduce-overhead' (CUDA graphs) crashes on Blackwell — do not use.
        #
        # bf16_weights: separate BF16 copy of the weights for inference, the
        # training net stays FP32. ~1.5-2x vs autocast(bf16): no FP32→BF16
        # cast on every weight read.
        # trt_inference: inference through TensorRT instead of torch.compile. Measured
        # 14.09 on 47M/384ch — 1.40x on batch 96, the best move agrees in 100% of
        # positions, the evaluation differs by 0.0008. The engine is built for the fresh
        # weights right here, because generate_games creates the MCTS every iteration.
        self._trt = bool(trt_inference) and torch.cuda.is_available()
        self._cuda_engine = bool(cuda_engine) and torch.cuda.is_available() and not self._trt
        self._q_fpu_weight = max(0.0, min(1.0, float(q_fpu_weight)))
        raw_net_q = net._orig_mod if hasattr(net, '_orig_mod') else net
        self._bf16_weights = (
            bf16_weights and torch.cuda.is_available()
            and not self._trt and not self._cuda_engine
        )
        if self._bf16_weights:
            import copy as _copy
            # Unwrap _orig_mod if net is already under torch.compile.
            src = net._orig_mod if hasattr(net, '_orig_mod') else net
            inference_net = _copy.deepcopy(src).to(torch.bfloat16).eval()
            self.net = inference_net
        else:
            self.net = net
        self.device = device
        self.c_puct = c_puct
        self.batch_size = batch_size
        self.add_dirichlet = add_dirichlet
        # Contempt: > 0 avoids draws, < 0 welcomes them (see new_tree).
        self.contempt = float(contempt)
        # Per-slot repetition planes during search (match training encoding).
        self._rep_search_perslot = bool(rep_search_perslot)
        # Base CPuct for Rust selection. None = engine default (1.745); callers
        # that train must pass `rust_c_puct` explicitly. `self.c_puct` remains the
        # value used by the GUI's Python-side search.
        self._rust_c_puct = None if rust_c_puct is None else float(rust_c_puct)
        # FPU reduction (pessimism towards unvisited moves). The engine default
        # 0.33 smears visits: measured 15.09 — after 400 simulations the top
        # move holds 14% of 28, and the search moves away from the moves the policy
        # (correlation +0.71 with the deep engine evaluation) considers best.
        self._rust_fpu = None if rust_fpu is None else float(rust_fpu)
        # Policy temperature before feeding the tree. In lc0 it is raised to
        # BLUR an over-sharp policy; here the case is the opposite — the policy is
        # smeared, so the temperature must be BELOW one.
        self._policy_temp = float(policy_temp)
        self._value_err_power = max(0.0, float(value_err_weight_power))
        self._use_q_move = (
            self._q_fpu_weight > 0.0
            and bool(getattr(raw_net_q, "enable_q_head", False))
            and not self._trt
        )
        self._last_q_move = None
        self._dirichlet_eps = None if dirichlet_eps is None else float(dirichlet_eps)
        if self._dirichlet_eps is not None and not 0.0 <= self._dirichlet_eps <= 1.0:
            raise ValueError("dirichlet_eps must be in [0, 1]")
        self._parallel_sims = parallel_sims if parallel_sims is not None else PARALLEL_SIMS
        if self._parallel_sims < 1:
            raise ValueError("parallel_sims must be positive")
        self._warned_step_counts = set()
        if self._parallel_sims > 64:
            print(f"⚠️  parallel_sims={self._parallel_sims} > 64: PUCT exploration "
                  f"может ломаться из-за насыщения virtual_loss. Рекомендуется 16-64.")

        # torch.compile on top of the BF16 copy (if any) or the original net;
        # +15-50% raw inference speed on Blackwell with BF16.
        self._compile_mode = None if (self._trt or self._cuda_engine) else compile_mode
        # With TensorRT compilation is pointless: the graph will be replaced by
        # a ready engine anyway, and warming up the thing costs a minute per iteration.
        if self._compile_mode is not None and hasattr(torch, 'compile'):
            try:
                if hasattr(torch, "_dynamo") and hasattr(torch._dynamo, "config"):
                    torch._dynamo.config.recompile_limit = max(
                        int(getattr(torch._dynamo.config, "recompile_limit", 64)), 128
                    )
                # dynamic=False: shapes are bucketed, so compile sees a bounded
                # set of static shapes and can optimize them aggressively.
                self.net = torch.compile(self.net, mode=self._compile_mode, dynamic=False)
                print(f"🔥 torch.compile(mode={compile_mode!r}) — первый inference будет медленнее (warmup).")
            except Exception as e:
                print(f"⚠️  torch.compile failed: {e}. Откат на eager mode.")

        # Pinned BF16 (FP16 for TRT) buffer only with CUDA: on CPU pin_memory
        # raises and BF16 input into FP32 weights is a dtype mismatch.
        self._has_cuda = torch.cuda.is_available() and (device.type == "cuda")
        MAX_LEAVES = max(8192, batch_size * self._parallel_sims * 2)
        if self._has_cuda:
            # NCHW, NOT channels_last: GroupNorm-heavy net, channels_last is
            # ~10-15% slower (see experiments/perf/); NCHW also makes the H2D
            # copy a plain memcpy (measured 1.1-1.3x faster).
            if self._trt or self._cuda_engine or nn_cache:
                self.pinned_buf = torch.empty(
                    (MAX_LEAVES, INPUT_PLANES, BOARD_H, BOARD_W),
                    pin_memory=True,
                    dtype=torch.float16 if (self._trt or self._cuda_engine) else torch.bfloat16)
            else:
                # The regular search path allocates per-slot buffers in _launch.
                # Keep this large shared buffer lazy for direct synchronous calls.
                self.pinned_buf = None
        else:
            self.pinned_buf = torch.empty(
                (MAX_LEAVES, INPUT_PLANES, BOARD_H, BOARD_W),
                pin_memory=False, dtype=torch.float32)
            print("⚠️  CUDA не найдена — inference на CPU. Очень медленно, "
                  "training/eval скорее иллюстративные. Установите GPU + драйвер.")
        self.pinned_size = MAX_LEAVES
        if self._trt:
            from trt_engine import TRTNet
            # Engine ceiling — by the REAL upper bound of the batch (games in a
            # batch x parallel simulations, with a margin), not by the size of the
            # pinned buffer: that one is taken with a large excess (8192), and a
            # profile of such a width TensorRT cannot build.
            trt_max = min(MAX_LEAVES, batch_size * self._parallel_sims * 2)
            self.net = TRTNet(self.net, self.device, max_batch=trt_max, refit=True)
        elif self._cuda_engine:
            from cuda_engine_wrapper import CudaEngineNet
            ce_max = max(256, batch_size * self._parallel_sims)
            src = net._orig_mod if hasattr(net, '_orig_mod') else net
            self.net = CudaEngineNet(src, self.device, max_batch=ce_max)
        self.net.eval()

        # NN cache: for play (play_timed, ONNX engine); off in self-play and
        # the GUI search path — positions rarely repeat and the cache grows.
        self.nn_cache_enabled = nn_cache
        self.nn_cache_max = nn_cache_max
        self.nn_cache: "OrderedDict[bytes, tuple]" = OrderedDict() if nn_cache else None
        self._cache_hits = 0
        self._cache_misses = 0

        # KLD early exit (Lc0 smart pruning). After every kld_check_every steps
        # (once min_frac of the steps are done) the max KL between visit
        # distributions over all live games, divided by the sims added per
        # check, is compared to kld_threshold; below it → stop.
        # threshold=0 disables it.
        self.kld_threshold = float(kld_threshold)
        self.kld_check_every = max(1, int(kld_check_every))
        self.kld_min_sims_frac = float(kld_min_sims_frac)
        self.disable_early_stop = bool(disable_early_stop)
        self.forced_playouts_k = float(forced_playouts_k)
        self.rust_eval_cache_size = int(rust_eval_cache_size)
        self._kld_early_exits = 0       # how many times early-exit fired
        self._kld_total_calls = 0       # total search calls
        self._kld_sims_saved = 0        # total sims saved
        self._kld_sims_requested = 0    # total sims requested
        self._slot_bufs: dict = {}      # slot -> (in, pol_out, qdm_out, event), see _launch

    def clear_nn_cache(self) -> None:
        """Clears the cache — must be called after network weights are updated."""
        if self.nn_cache is not None:
            self.nn_cache.clear()
        self._cache_hits = 0
        self._cache_misses = 0

    def sync_weights(self, net) -> bool:
        """Refresh the inference copy's weights in-place so torch.compile stays warm."""
        if self._trt or self._cuda_engine:
            if hasattr(self.net, "refit_from_net") and getattr(self.net, "refit_enabled", False):
                self.net.refit_from_net(net)
                self.clear_nn_cache()
                self._last_value_err = np.empty((0,), dtype=np.float32)
                self._kld_early_exits = 0
                self._kld_total_calls = 0
                self._kld_sims_saved = 0
                self._kld_sims_requested = 0
                return True
            return False
        src = net._orig_mod if hasattr(net, "_orig_mod") else net
        dst = self.net._orig_mod if hasattr(self.net, "_orig_mod") else self.net
        if dst is not src:
            with torch.no_grad():
                for d_p, s_p in zip(dst.parameters(), src.parameters()):
                    d_p.copy_(s_p)
                for d_b, s_b in zip(dst.buffers(), src.buffers()):
                    d_b.copy_(s_b)
        dst.eval()
        self.clear_nn_cache()
        self._last_value_err = np.empty((0,), dtype=np.float32)
        self._kld_early_exits = 0
        self._kld_total_calls = 0
        self._kld_sims_saved = 0
        self._kld_sims_requested = 0
        return True

    def kld_stats(self) -> dict:
        """KLD-early-exit statistics. Useful for logging."""
        if self._kld_total_calls == 0:
            return {"exit_rate": 0.0, "savings": 0.0, "calls": 0}
        return {
            "exit_rate": self._kld_early_exits / self._kld_total_calls,
            "savings": (self._kld_sims_saved / self._kld_sims_requested
                        if self._kld_sims_requested > 0 else 0.0),
            "calls": self._kld_total_calls,
        }

    @torch.no_grad()
    def _infer(self, tensors, hashes=None):
        """
        Batched GPU inference with optional NN cache (transposition table).

        tensors: np.ndarray (N, FLAT_SIZE) or List.
        hashes:  optional List[int] u64 — board hashes as cache keys.

        Returns (policies, q_values, d_values, mlh_values).
        """
        if isinstance(tensors, list):
            if len(tensors) == 0:
                empty_p = np.empty((0, POLICY_SIZE), dtype=np.float32)
                empty_v = np.empty((0,), dtype=np.float32)
                self._last_value_err = empty_v.copy()
                self._last_q_move = None
                return empty_p, empty_v, empty_v.copy(), empty_v.copy()
            tensors = np.stack(tensors, axis=0).reshape(len(tensors), FLAT_SIZE)

        n = tensors.shape[0]
        if n == 0:
            empty_p = np.empty((0, POLICY_SIZE), dtype=np.float32)
            empty_v = np.empty((0,), dtype=np.float32)
            self._last_value_err = empty_v.copy()
            self._last_q_move = None
            return empty_p, empty_v, empty_v.copy(), empty_v.copy()

        # === NN cache fast-path ===
        if self.nn_cache_enabled and self.nn_cache is not None:
            if hashes is not None and len(hashes) == n:
                keys: list = list(hashes) if not isinstance(hashes, list) else hashes
            else:
                arr_for_keys = np.ascontiguousarray(tensors.reshape(n, -1), dtype=np.float32)
                keys = [bytes(arr_for_keys[i].data) for i in range(n)]
            uncached_idx = []
            policies = np.empty((n, POLICY_SIZE), dtype=np.float32)
            q_values = np.empty(n, dtype=np.float32)
            d_values = np.empty(n, dtype=np.float32)
            m_values = np.empty(n, dtype=np.float32)
            e_values = np.zeros(n, dtype=np.float32)
            qm_values = np.full((n, POLICY_SIZE), np.nan, dtype=np.float32) if self._use_q_move else None
            for i, k in enumerate(keys):
                cached = self.nn_cache.get(k)
                if cached is None:
                    uncached_idx.append(i)
                else:
                    if len(cached) == 6:
                        p, q, d, m, e, qm = cached
                    elif len(cached) == 5:
                        p, q, d, m, e = cached; qm = None
                    else:
                        p, q, d, m = cached; e = 0.0; qm = None
                    policies[i] = p
                    q_values[i] = q
                    d_values[i] = d
                    m_values[i] = m
                    e_values[i] = e
                    if qm_values is not None and qm is not None:
                        qm_values[i] = qm
                    self.nn_cache.move_to_end(k)
            self._cache_hits   += (n - len(uncached_idx))
            self._cache_misses += len(uncached_idx)
            if not uncached_idx:
                self._last_value_err = e_values
                self._last_q_move = qm_values
                return policies, q_values, d_values, m_values
            uncached_tensors = tensors[uncached_idx]
            p_un, q_un, d_un, m_un = self._infer_raw_nn(uncached_tensors)
            e_un = self._last_value_err
            qm_un = self._last_q_move
            for j, i in enumerate(uncached_idx):
                policies[i] = p_un[j]
                q_values[i] = q_un[j]
                d_values[i] = d_un[j]
                m_values[i] = m_un[j]
                e_values[i] = e_un[j]
                if qm_values is not None and qm_un is not None:
                    qm_row = qm_un[j].copy()
                    qm_values[i] = qm_row
                    self.nn_cache[keys[i]] = (p_un[j].copy(), float(q_un[j]),
                                              float(d_un[j]), float(m_un[j]), float(e_un[j]), qm_row)
                else:
                    self.nn_cache[keys[i]] = (p_un[j].copy(), float(q_un[j]),
                                              float(d_un[j]), float(m_un[j]), float(e_un[j]))
                if len(self.nn_cache) > self.nn_cache_max:
                    self.nn_cache.popitem(last=False)
            self._last_value_err = e_values
            self._last_q_move = qm_values
            return policies, q_values, d_values, m_values

        return self._infer_raw_nn(tensors)

    def _batch_target(self, n: int) -> int:
        if self._cuda_engine:
            if n <= 32:
                return _bucket_size(n, self._parallel_sims, pow2=False)
            return ((n + 31) // 32) * 32
        return _bucket_size(n, self._parallel_sims, pow2=self._compile_mode is not None)

    def _stage_input(self, tensors, buf=None):
        """Leaves → padded device tensor. buf — pinned staging buffer to use
        (default: the shared one). Returns (x, n)."""
        n = tensors.shape[0]
        # Pad to a bucket (see _bucket_size): bounded shapes for torch.compile /
        # CUDA Graphs, minimal padding in eager mode.
        target = self._batch_target(n)
        n_pad = target - n
        arr = np.ascontiguousarray(
            tensors.reshape(n, INPUT_PLANES, BOARD_H, BOARD_W)
        )
        use_f16 = self._trt or self._cuda_engine
        if buf is None:
            if self.pinned_buf is None:
                cap = max(self.pinned_size, target)
                buf_dtype = ((torch.float16 if use_f16 else torch.bfloat16)
                             if self._has_cuda else torch.float32)
                self.pinned_buf = torch.empty(
                    (cap, INPUT_PLANES, BOARD_H, BOARD_W),
                    pin_memory=self._has_cuda,
                    dtype=buf_dtype)
            buf = self.pinned_buf
        if target <= buf.shape[0]:
            b = buf[:target]
            # copy_(fp32) casts to buf's dtype (BF16/FP16 on CUDA, FP32 on CPU).
            b[:n].copy_(torch.from_numpy(arr))
            if n_pad > 0:
                # Padding rows are discarded: duplicate existing rows in place.
                filled = n
                while filled < target:
                    take = min(filled, target - filled)
                    b[filled:filled + take].copy_(b[:take])
                    filled += take
            return b.to(self.device, non_blocking=True), n
        # Pinned buffer exceeded: same dtype rule as the buffer.
        if n_pad > 0:
            pad_idx = np.arange(n_pad) % n
            arr = np.concatenate([arr, arr[pad_idx]], axis=0)
        target_dtype = (torch.float16 if use_f16 else
                        torch.bfloat16) if self._has_cuda else torch.float32
        cpu_t = torch.from_numpy(arr).to(target_dtype)
        return cpu_t.to(self.device, non_blocking=True), n

    def _forward_post(self, x):
        """Forward + postprocessing on the device. Returns float32 device
        tensors (policies, q, d, m, err, q_move) over the padded batch."""
        use_verr = (self._value_err_power > 0.0) and not self._trt
        use_qm = self._use_q_move
        if self._trt or self._cuda_engine or self._bf16_weights or not self._has_cuda:
            # TRT: FP16 engine; BF16 weights + BF16 input; CPU: all FP32.
            if use_qm:
                out = self.net(x, return_value_err=use_verr, return_q_move=True)
            elif use_verr:
                out = self.net(x, return_value_err=True)
            else:
                out = self.net(x)
        else:
            # FP32 weights on CUDA: autocast runs matmul/conv in BF16 on the fly.
            with torch.amp.autocast(device_type='cuda', dtype=torch.bfloat16):
                if use_qm:
                    out = self.net(x, return_value_err=use_verr, return_q_move=True)
                elif use_verr:
                    out = self.net(x, return_value_err=True)
                else:
                    out = self.net(x)

        # Output variants: (policy, wdl, mlh, future[, aux_or_verr]) / (policy, wdl, mlh) /
        # (policy, wdl) for old checkpoints. future is not needed at inference.
        aux_or_verr = None
        if isinstance(out, tuple) and len(out) == 5:
            logits, values, mlh_raw, _, aux_or_verr = out
        elif isinstance(out, tuple) and len(out) == 4:
            logits, values, mlh_raw, _ = out
        elif isinstance(out, tuple) and len(out) == 3:
            logits, values, mlh_raw = out
        else:
            logits, values = out
            mlh_raw = None

        # nan_to_num on the GPU: `.isnan().any()` guards forced a device→host
        # sync per batch. Zeros → uniform softmax / neutral value.
        logits_f = torch.nan_to_num(logits.float(), nan=0.0, posinf=0.0, neginf=0.0)
        values_f = torch.nan_to_num(values.float(), nan=0.0, posinf=0.0, neginf=0.0)

        if self._policy_temp != 1.0:
            # Temperature on the logits before softmax, not a power of the probabilities.
            logits_f = logits_f / self._policy_temp
        policies = torch.softmax(logits_f, dim=1)

        if values_f.shape[-1] == 3:
            wdl_probs = torch.softmax(values_f, dim=1)
            q = wdl_probs[:, 0] - wdl_probs[:, 2]
            d = wdl_probs[:, 1]
        else:
            q = values_f.view(-1)
            d = None
        m = None
        if mlh_raw is not None:
            # sigmoid raw → ∈ [0, 1] (share of the game left).
            mlh_f = torch.nan_to_num(mlh_raw.float(), nan=0.0, posinf=0.0, neginf=0.0)
            m = torch.sigmoid(mlh_f).view(-1)
        err = None
        if isinstance(aux_or_verr, dict):
            raw_err = aux_or_verr.get("value_err")
        else:
            raw_err = aux_or_verr
        if raw_err is not None:
            ef = torch.nan_to_num(raw_err.float(), nan=0.0, posinf=0.0, neginf=0.0)
            err = torch.sigmoid(ef).view(-1)
        q_move = None
        if use_qm and isinstance(aux_or_verr, dict):
            raw_qm = aux_or_verr.get("q_move")
            if raw_qm is not None:
                q_move = torch.tanh(torch.nan_to_num(raw_qm.float(), nan=0.0, posinf=0.0, neginf=0.0))
        return policies, q, d, m, err, q_move

    @torch.no_grad()
    def _infer_raw_nn(self, tensors):
        """Direct batched NN call without cache. tensors: ndarray (N, FLAT_SIZE).
        Returns (policies, q, d, m)."""
        n = tensors.shape[0]
        if n == 0:
            empty_p = np.empty((0, POLICY_SIZE), dtype=np.float32)
            empty_v = np.empty((0,), dtype=np.float32)
            self._last_q_move = None
            return empty_p, empty_v, empty_v.copy(), empty_v.copy()
        x, n = self._stage_input(tensors)
        pol, q, d, m, err, qm = self._forward_post(x)
        policies = pol.cpu().numpy()
        q_values = q.cpu().numpy()
        d_values = d.cpu().numpy() if d is not None else np.zeros_like(q_values)
        m_values = m.cpu().numpy() if m is not None else np.zeros_like(q_values)
        e_values = err.cpu().numpy() if err is not None else np.zeros_like(q_values)
        self._last_value_err = e_values[:n]
        self._last_q_move = qm.cpu().numpy()[:n] if qm is not None else None
        return policies[:n], q_values[:n], d_values[:n], m_values[:n]

    def _can_async(self) -> bool:
        # The cache needs the answer at once; nothing is known about the TRT engine's stream.
        return self._has_cuda and not self._trt and not self.nn_cache_enabled

    @torch.no_grad()
    def _launch(self, tensors, slot: int):
        """Queue a batch to the GPU and return without waiting for the answer.

        slot — the number of its own set of pinned buffers (input and outputs).
        Trap: a slot's buffer is reused only after _wait of that same
        slot. Self-play works that way — the group waits for its answer, applies it and
        only then queues the next batch; two slots = two batches in flight."""
        n = tensors.shape[0]
        target = self._batch_target(n)
        bufs = self._slot_bufs.get(slot)
        if bufs is None or bufs[0].shape[0] < target:
            cap = max(target, self.batch_size * self._parallel_sims)
            cap = self._batch_target(cap)
            # Its own input, not the shared pinned_buf: the synchronous _infer takes that one.
            qm_out = (torch.empty((cap, POLICY_SIZE), dtype=torch.float32, pin_memory=True)
                      if self._use_q_move else None)
            in_dtype = torch.float16 if (self._trt or self._cuda_engine) else torch.bfloat16
            bufs = (torch.empty((cap, INPUT_PLANES, BOARD_H, BOARD_W),
                                pin_memory=True, dtype=in_dtype),
                    torch.empty((cap, POLICY_SIZE), dtype=torch.float32, pin_memory=True),
                    torch.empty((cap, 4), dtype=torch.float32, pin_memory=True),
                    torch.cuda.Event(),
                    qm_out)
            self._slot_bufs[slot] = bufs
        in_buf, pol_out, qdm_out, ev, qm_out = bufs
        x, n = self._stage_input(tensors, in_buf)
        pol, q, d, m, err, qm = self._forward_post(x)
        zeros = torch.zeros_like(q)
        qdm = torch.stack([q, d if d is not None else zeros,
                           m if m is not None else zeros,
                           err if err is not None else zeros], dim=1)
        pol_out[:n].copy_(pol[:n], non_blocking=True)
        qdm_out[:n].copy_(qdm[:n], non_blocking=True)
        has_qm = (qm is not None and qm_out is not None)
        if has_qm:
            qm_out[:n].copy_(qm[:n], non_blocking=True)
        ev.record()
        return slot, n, has_qm

    def _wait(self, handle):
        """Wait for a batch from _launch. The arrays are views on the slot's pinned
        buffers: valid until the next _launch into that slot."""
        slot, n, has_qm = handle
        _, pol_out, qdm_out, ev, qm_out = self._slot_bufs[slot]
        ev.synchronize()
        qdm = qdm_out[:n].numpy()
        return (pol_out[:n].numpy(), np.ascontiguousarray(qdm[:, 0]),
                np.ascontiguousarray(qdm[:, 1]), np.ascontiguousarray(qdm[:, 2]),
                np.ascontiguousarray(qdm[:, 3]),
                qm_out[:n].numpy() if has_qm else None)

    def raw_policies(self, engines: List) -> np.ndarray:
        """The network policy WITHOUT search — one pass per position.

        For a match of "an intuition move" against "a search move": this cannot be
        settled by an external arbiter (the classical FSF evaluation is weak in quiet positions), only by points."""
        arr = np.ascontiguousarray(
            np.stack([np.asarray(e.get_board_tensor(), dtype=np.float32)
                      for e in engines]))
        policies, _, _, _ = self._infer(arr)
        return policies

    def new_tree(self, engines: List, seed: Optional[int] = None):
        """Fresh RustMCTS over `engines`, configured from this instance's flags.

        `seed` fixes the Rust-side RNG (root Dirichlet noise). Left None the
        engine seeds itself from the clock, which is what self-play wants; tests
        and A/B runs pass a seed so two runs can be compared directly."""
        rust_mcts = _RustMCTS(engines, self._parallel_sims,
                              None if seed is None else int(seed))
        if self.contempt != 0.0:
            rust_mcts.set_contempt(self.contempt)
        # add_dirichlet=False (eval / FSF / lagged) must disable root noise in Rust.
        if not self.add_dirichlet:
            rust_mcts.set_add_dirichlet(False)
        if self._rep_search_perslot:
            rust_mcts.set_rep_search_perslot(True)
        if self._rust_c_puct is not None:
            rust_mcts.set_c_puct(self._rust_c_puct)
        if self._dirichlet_eps is not None:
            rust_mcts.set_dirichlet_eps(self._dirichlet_eps)
        if self._rust_fpu is not None:
            rust_mcts.set_fpu_reduction(self._rust_fpu)
        if getattr(self, "_value_err_power", 0.0) > 0.0:
            rust_mcts.set_value_err_weight_power(self._value_err_power)
        if getattr(self, "_q_fpu_weight", 0.0) > 0.0:
            rust_mcts.set_q_fpu_weight(self._q_fpu_weight)
        if getattr(self, "forced_playouts_k", 0.0) > 0.0:
            rust_mcts.set_forced_playouts_k(self.forced_playouts_k)
        if getattr(self, "rust_eval_cache_size", 0) > 0:
            rust_mcts.set_eval_cache_size(self.rust_eval_cache_size)
        return rust_mcts

    def run_search(self, rust_mcts, simulations: int, deadline: float = None) -> None:
        """Run one search on an existing tree: collect → infer → apply, with
        Lc0-style KLD early exit. Leaves the tree in place, so callers doing
        tree reuse (self-play, game_stats) drive the same loop as one-shot
        callers instead of each keeping their own copy of it."""
        for _ in self.search_steps(rust_mcts, simulations, deadline):
            pass

    def search_steps(self, rust_mcts, simulations: int, deadline: float = None,
                     slot: int = 0):
        """The same search as run_search, but as a generator: yields right after
        the batch of leaves has gone to the GPU. While the GPU computes, the caller
        can collect leaves of another tree (self-play in groups); the next next() waits for
        the answer, applies it and queues a new batch. Every concurrently live generator must have its own slot.

        The outputs are applied right after its own collect_leaves: deferred
        application did not work, collect_leaves resets `pending` in Rust, and the outputs
        of the previous batch landed on fresh leaves."""
        parallel = self._parallel_sims
        steps = max(1, (simulations + parallel - 1) // parallel)
        if steps < 12 and steps not in self._warned_step_counts:
            self._warned_step_counts.add(steps)
            print(f"⚠️  simulations={simulations}, parallel_sims={parallel} дают только "
                  f"{steps} последовательных раундов PUCT; рекомендуется >= 12. "
                  "Такая цель обучения может выродиться в равномерную.")
        kld_enabled = self.kld_threshold > 0.0
        kld_min_steps = int(np.ceil(steps * self.kld_min_sims_frac))
        async_ok = self._can_async()
        # How many simulations were really done: the order is not the fact if the
        # deadline or an early exit on convergence fired. Needed for an honest game record.
        sims_done = 0
        self.last_sims_done = 0
        if kld_enabled:
            rust_mcts.kld_reset_all()
        self._kld_total_calls += 1
        self._kld_sims_requested += simulations

        min_decided = (-1 if self.disable_early_stop
                       else max(10, int(np.ceil(simulations * self.kld_min_sims_frac)))
                       if kld_enabled else 10)
        for step in range(steps):
            # Hard deadline for timed play: checked between batches — a batch cannot be
            # interrupted halfway, Rust is waiting for the network's outputs on its leaves.
            if deadline is not None and step > 0 and time.perf_counter() >= deadline:
                break
            leaf_matrix = rust_mcts.collect_leaves(simulations, min_decided)
            if leaf_matrix.shape[0] == 0:
                # Exit if no game can accept more leaves (finished/terminal/decided);
                # otherwise all selections hit terminals and rolled back — keep going.
                if not rust_mcts.has_active_games(simulations, min_decided):
                    break
                continue
            sims_done += int(leaf_matrix.shape[0])
            self.last_sims_done = sims_done
            curr_counts = rust_mcts.get_current_batch_counts()
            if async_ok:
                handle = self._launch(leaf_matrix, slot)
                del leaf_matrix
                yield
                p, v, d, m, ve, qm = self._wait(handle)
            else:
                curr_hashes = rust_mcts.get_leaf_hashes() if self.nn_cache_enabled else None
                p, v, d, m = self._infer(leaf_matrix, hashes=curr_hashes)
                ve = self._last_value_err if self._value_err_power > 0.0 else None
                qm = self._last_q_move if self._use_q_move else None
                yield
            if qm is not None:
                rust_mcts.apply_inference_buffered(
                    np.ascontiguousarray(p, dtype=np.float32),
                    np.ascontiguousarray(v, dtype=np.float32),
                    np.ascontiguousarray(d, dtype=np.float32),
                    np.ascontiguousarray(m, dtype=np.float32),
                    curr_counts,
                    None if ve is None else np.ascontiguousarray(ve, dtype=np.float32),
                    np.ascontiguousarray(qm, dtype=np.float32),
                )
            else:
                rust_mcts.apply_inference_buffered(
                    np.ascontiguousarray(p, dtype=np.float32),
                    np.ascontiguousarray(v, dtype=np.float32),
                    np.ascontiguousarray(d, dtype=np.float32),
                    np.ascontiguousarray(m, dtype=np.float32),
                    curr_counts,
                    None if ve is None else np.ascontiguousarray(ve, dtype=np.float32),
                )

            if (kld_enabled and step >= kld_min_steps
                    and (step + 1) % self.kld_check_every == 0
                    and step + 1 < steps):
                max_kl = rust_mcts.kld_snapshot_and_check()
                if max_kl != float('inf'):
                    kl_gain = max_kl / max(1, self.kld_check_every * parallel)
                    if kl_gain < self.kld_threshold:
                        self._kld_early_exits += 1
                        self._kld_sims_saved += (steps - step - 1) * parallel
                        break
        self.last_sims_done = sims_done

    def search_games(self, engines: List, simulations: int = 80,
                     deadline: float = None) -> List[np.ndarray]:
        return self.search_games_with_values(engines, simulations, deadline)[0]

    def search_games_with_values(self, engines: List, simulations: int = 80,
                                 deadline: float = None):
        """Returns (policies, values). values are needed for resign logic.

        If self.kld_threshold > 0, MCTS may stop early when the
        visit distribution stops changing (Lc0 smart pruning).
        """
        rust_mcts = self.new_tree(engines)
        self.run_search(rust_mcts, simulations, deadline)
        raw_policies = rust_mcts.get_policies()
        raw_values   = rust_mcts.get_values()
        policies = [np.array(p, dtype=np.float32) for p in raw_policies]
        return policies, np.array(raw_values, dtype=np.float32)

