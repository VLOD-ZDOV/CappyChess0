# ♛ Capablanca Chess Zero

> **An open AlphaZero-style engine for 10×8 Capablanca Chess** — trained from pure self-play, with a native C++20/Qt6 desktop analyzer, an Android app, and a Rust MCTS core.

*[Русская версия](README_RU.md)* · [Latest Release](../../releases/latest)

---

## ⚡ One-Line Install (Desktop GUI)

No Python, no PyTorch, no compilation. The GUI downloads the latest `.onnx` network from GitHub Releases and supports one-click app updates in **Settings**.

**Linux (x64, requires system Qt6):**
```bash
curl -fsSL https://raw.githubusercontent.com/VLOD-ZDOV/CappyChess0/main/native/install.sh | bash
```

**Windows (PowerShell):**
```powershell
irm https://raw.githubusercontent.com/VLOD-ZDOV/CappyChess0/main/native/install.ps1 | iex
```

**Android (arm64):** download the signed `.apk` from [Releases](../../releases/latest) (includes a built-in **Update APK from GitHub** button in Settings).

---

## 📈 Strength Progression

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/elo-releases-dark.svg">
  <img alt="Release-by-release Elo progression over 4.0: 6.0 +215, 6.1 +538, 6.2 +924, 6.3 +1254, 7.0 +1429, 7.1 +1507, 8.0-T +1857, 8.0 29M +1913, 9.0 31M +2152" src="assets/elo-releases-light.svg">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/elo-iterations-dark.svg">
  <img alt="Measured Elo across training iterations anchored at 6.0 = 0, rising from 6.1 (+309) and 6.2 (+677) through 6.3 (+1094), 7.0 (+1269), 7.1 (+1347), Smolgen warm-start (+1554), 8.0-T (+1697), 8.0 29M (+1753), and the 9.0 line (+1992)" src="assets/elo-iterations-light.svg">
</picture>

| Release | Architecture | Params | Step Gain | Cumulative Elo | Key Result / Anchor |
|---|---|---|---|---|---|
| **4.0** | ResNet `256ch x 15` | 56.6M | base | 0 | Baseline reference |
| **6.0** | ResNet+Trans `256ch x 10+10` | 28.6M | +215 | +215 | `77.5%` (85W/16D/19L) vs `4.0` at 800 sims |
| **6.1** | ResNet+Trans `256ch x 10+10` | 28.5M | +323 | +538 | `86.5%` (164W/18D/18L) vs `6.0`; iter 250 |
| **6.2** | Hybrid `384ch x 10+10`, attn-policy | 47.0M | +386 | +924 | `90.2%` (173W/15D/12L) vs `6.1` at 800 sims |
| **6.3** | Hybrid `384ch x 10+10`, attn-policy | 47.0M | +330 | +1254 | `87.0%` (79W/16D/5L) vs `6.2`; `86.0%` vs FSF NNUE Skill 10 |
| **7.0** | Distillate `384ch x 5+5 FFNx2` | 21.6M | +175 | +1429 | `73.2%` (193W/53D/54L) vs `6.3`; `77.5%` vs FSF-1000n |
| **7.1** | Hybrid `384ch x 10+10` (iter 1000) | 47.3M | +78 | +1507 | `61.0%` (158W/50D/92L) vs `7.0`; `75.5%` vs FSF-1000n |
| **8.0-T** | `384ch x 10+10` + `Smolgen-128` | 55.4M | +350 | +1857 | `87.5%` at iter25 + `+12` at iter57; `80.2%` vs FSF-1k, `12.5%` vs FSF-10k |
| **8.0** | Distillate `384ch x 5+5` + `Smolgen-128` | 29.0M | +56 | +1913 | `58.0%` (38W/40D/22L) vs `8.0-T` in `10s+0.15s` timed match |
| **9.0** | `384ch x 5+5` + `ChessRayMix` + `Smolgen-128` | 31.0M | +239 | +2152 | `79.8%` (144W/31D/25L) vs `8.0` at 800 sims; `91.5%` vs FSF-1k, `24.5%` vs FSF-10k; `+44 Elo` timed (`c_puct=1.0, ptemp=1.3`) |

Cumulative Elo sums direct match gains across consecutive releases; internal iteration checkpoints on the right chart are anchored at `6.0 = 0`. Full game archive (`capablanca-archive-2026-12-05.tar.zst.part00..02`) is attached to release `7.1`.

<details>
<summary>📊 Direct Gauntlet: 8.0 (29.0M) vs Past Releases at 1 Node & 100 Nodes (200 games each)</summary>

All matches played 200 color-reversed games from `balanced_8ply.txt` without opening temperature. Release `4.0` used an earlier 20-plane board encoding and cannot be loaded alongside the current 139-plane engine.

#### 1 Node per Move (Pure Policy Argmax, No Tree Search)

| Opponent | Architecture | W / D / L (`8.0`) | Score | 95% CI | Elo Diff |
|---|---|---|---|---|---|
| **5.0** (`256-15_39`) | ResNet+Trans `256ch x 15+4`, 56.6M | 198 / 2 / 0 | **99.5%** | [97.2%, 99.9%] | **+920** |
| **5.1** (`256x15-90`) | ResNet+Trans `256ch x 15+4`, 56.6M | 194 / 6 / 0 | **98.5%** | [95.7%, 99.5%] | **+727** |
| **5.1** (`384x15-5`) | ResNet+Trans `384ch x 15+4`, 82.0M | 195 / 5 / 0 | **98.8%** | [96.1%, 99.6%] | **+766** |
| **6.0** | Hybrid `256ch x 10+10`, 28.5M | 193 / 6 / 1 | **98.0%** | [95.0%, 99.2%] | **+676** |
| **6.1** | Hybrid `256ch x 10+10`, 28.5M | 188 / 9 / 3 | **96.2%** | [92.6%, 98.1%] | **+561** |
| **6.2** | Hybrid `384ch x 10+10`, 47.0M | 163 / 20 / 17 | **86.5%** | [81.1%, 90.6%] | **+323** |
| **6.3** | Hybrid `384ch x 10+10`, 47.0M | 123 / 45 / 32 | **72.8%** | [66.2%, 78.4%] | **+171** |

#### 100 Nodes per Move (MCTS Search)

| Opponent | Architecture | W / D / L (`8.0`) | Score | 95% CI | Elo Diff |
|---|---|---|---|---|---|
| **5.0** (`256-15_39`) | ResNet+Trans `256ch x 15+4`, 56.6M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **5.1** (`256x15-90`) | ResNet+Trans `256ch x 15+4`, 56.6M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **5.1** (`384x15-5`) | ResNet+Trans `384ch x 15+4`, 82.0M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **6.0** | Hybrid `256ch x 10+10`, 28.5M | 200 / 0 / 0 | **100.0%** | [98.1%, 100.0%] | **> +900** |
| **6.1** | Hybrid `256ch x 10+10`, 28.5M | 198 / 0 / 2 | **99.0%** | [96.4%, 99.7%] | **+798** |
| **6.2** | Hybrid `384ch x 10+10`, 47.0M | 186 / 10 / 4 | **95.5%** | [91.7%, 97.6%] | **+531** |
| **6.3** | Hybrid `384ch x 10+10`, 47.0M | 155 / 26 / 19 | **84.0%** | [78.3%, 88.4%] | **+288** |

</details>

---

## 🖥️ Screenshots

![Desktop C++20/Qt6 GUI](assets/gui_desktop.png)

<details>
<summary>🎬 Sample game: Author (White) vs Capablanca 8.0 (Black, 50 sims, 0-1)</summary>

![Author vs Capablanca 8.0 (50 sims, 0-1)](assets/author_vs_net_8_0.gif)

</details>

---

## 🧠 Neural Network Architecture & Design Rationale

### Current Release Stack (`9.0`, `31.0M`)

- **Release `9.0`:** `384ch x 5res + 5tb(12h) [31.0M]` with `ChessRayMix`, `attn-policy`, `smolgen` (`128`), `qk-norm`, `swiglu`, `rmsnorm`, `no-qkv-bias`, `abs-pos`, `wide-value`, `ffn x 4`, `WDL + MLH`, plus training-only `attack-head`, `hl-gauss`, `opt-policy`, `value-err`, and 3-ply `MTP` (`115 MB` FP32 ONNX with `policy_temp=1.3` baked in)
- **Previous Teacher (`8.0-T`):** `384ch x 10res + 10tb(12h) [55.4M]` (distilled into `8.0` `29.0M`)

```
Input (B, 139, 8, 10)
  │
  ▼
Stem: Conv 3×3 (384ch) → GroupNorm(8ch/grp) → Mish
  │
  ▼
Residual Tower (9.0): 5× [Conv → GN → Mish → Conv → GN + SE + Skip] + 2× ChessRayMix (mid & end)
  │
  ▼  reshape → 80 tokens (10×8 board) + learnable abs-pos embedding
Transformer Tower (9.0): 5× Pre-LN (RMSNorm)
  ├── MHA (12 heads, no-qkv-bias) + QK-Norm + 2D RPB + Smolgen-128 (+ optional LOS/X-Ray bias)
  └── SwiGLU FFN (ffn×4)
  │
  ├──► Policy Head: Bilinear Attention over 80 squares + Optimistic Policy delta → 7,000 actions
  ├──► Value Head: Wide WDL (512ch → 3 logits: Win / Draw / Loss) + MLH (plies/200)
  └──► Aux Heads (train only, 0% inference cost): Attack Map + HL-Gauss (21 bins) + Value Error + 3-ply MTP
```

- **Input Representation (`139 × 8 × 10`):** 8 history plies × 17 planes (8 own piece types, 8 opponent piece types, repetition flag) + 3 meta planes (castling rights, halfmove clock, constant ones), canonically flipped to the side-to-move's perspective.
- **Policy Space (`7,000` actions):** indices `0..6399` encode `from_sq * 80 + to_sq`; `6400..6999` encode promotions across all 6 piece types (`Q, R, B, N, A, C`).

### Why This Architecture?

| Component | Why It Was Chosen |
|---|---|
| **Hybrid ResNet + Transformer (`5+5` in `9.0`, `10+10` in `8.0-T`) + `ChessRayMix`** | Convolutions cheaply model local piece geometry (pawn chains, knight forks), `ChessRayMix` propagates 8-ray occlusions and knight jumps in one fused Triton pass, and self-attention connects any two squares on the wider `10×8` board in one hop — critical for compound pieces (Archbishop, Chancellor). |
| **`Smolgen-128` + `RelativePositionBias` + `abs-pos`** | RPB adds translation-invariant `(Δrank, Δfile)` biases, `abs-pos` anchors edge/corner/back-rank geometry, and `Smolgen` squeezes the board into a 128-dim vector to generate position-dependent attention biases (e.g. open vs. closed positions) with a shared projection and zero-init. |
| **`RMSNorm` + `QK-Norm` + `no-qkv-bias`** | Pre-LN `RMSNorm` and `QK-Norm` prevent attention logit explosion in deep transformer stacks without the extra overhead of `LayerNorm` mean-centering; dropping QKV bias saves parameters without hurting quality. |
| **`SwiGLU` (`ffn×4`)** | Gated linear units with SiLU gating outperform plain ReLU/GELU FFNs per parameter in the transformer trunk. |
| **`GroupNorm` + `Mish` in ResNet** | MCTS inference runs at variable batch sizes (down to `batch=1`) over a shifting self-play distribution. `GroupNorm` (8 channels/group) has no running stats, eliminating train/eval drift. |
| **Bilinear Attention Policy Head** | A dense linear head to `7,000` actions on `10×8` costs `17.9M` parameters; the bilinear `Q/K` attention head shrinks it to `0.18M` parameters while naturally modeling `from → to` square affinity. |
| **Wide WDL + MLH + Train-Only Aux Heads** | WDL (`3` logits) models draw-heavy chess outcomes better than a scalar tanh value; `wide-value` (`512ch`) adds capacity to the value bottleneck; `MLH` guides mate speed, while `Attack`, `HL-Gauss`, `Value Error`, and `3-ply MTP` provide dense supervision at `0%` inference cost. |
| **Distillation (`55.4M` → `29.0M`)** | The `5+5` distillate preserves the teacher's positional knowledge while running `1.56×` faster on GPU (`5,931` vs `3,798` sims/s) and `1.92×` faster on CPU (`166` vs `87` pos/s vs `7.1`). Under equal time (`10s + 0.15s`), extra search depth lets `8.0` beat the `55.4M` teacher by `+56 Elo` (`58.0%`). |

### Architecture Comparison: Capablanca Chess Zero vs Leela Chess Zero (BT4 / BT5)

| Component | Capablanca Chess Zero | Lc0 (BT4 / BT5) | Practical Effect |
|---|---|---|---|
| **2D occlusion ray scan + knight graph (`ChessRayMix`)** | Custom fused Triton op (`ray_scan_triton.py`, active in `9.0`: `+134` -> `+239 Elo` vs `8.0`) | No | Models pins, rays, and knight/compound jumps in one pass (`-0.94%` compiled speed overhead) |
| **Backbone structure** | Hybrid ResNet + Transformer (`5+5` / `10+10`, `29M-55M`, 10x8) | Pure Transformer (`15` layers, `~190M`, 8x8) | Fast local patterns plus global board view in a compact model |
| **Normalization** | Pre-LN `RMSNorm`, `GroupNorm`, `QK-Norm` | Post-LayerNorm + DeepNet | Stable attention logits and safe variable-batch inference down to `batch=1` |
| **Attention and FFN** | SDPA attention + `SwiGLU` (`--gated-attention` is opt-in and measured neutral, ~1% slower) | Standard MHA + `Mish` FFN | Higher accuracy per parameter on the 10x8 board |
| **Positional encoding** | `Smolgen` + `2D RPB` + `abs-pos` | `Smolgen` (plus RPE/RoPE tests in BT5) | Combines fixed 2D move geometry with position-dependent biases |
| **Value head** | Wide `WDL` + `HL-Gauss` (`9.0`: `91.5%` vs FSF-1000n, `24.5%` vs FSF-10000n) | `WDL` + scalar Q | Better calibrated evaluations across bins |
| **Tactical aux supervision** | `Attack / Defense Head` + 3-ply `MTP` (`--mtp-head`, `0%` inference cost) | No | Teaches square control and 3-ply tactics at 0% inference overhead |
| **Legal-move policy mask** | Masked softmax over 7,000 actions during training (`9.0` line) | Fixed 1,858-move space without dynamic training mask | Avoids wasting capacity on illegal moves on the larger 10x8 board |
| **Optimizer and replay** | `AdamW` (`Muon` opt-in); `Blunder Replay` (`+22 Elo` A/B at 800 sims, `-21 Elo` timed); `3-ply MTP + Optimistic Policy + Value Error` (`9.0`: `+239 Elo` vs `8.0` at 800 sims, `+44 Elo` extra timed with `c_puct=1.0, policy_temp=1.3`); `value_err` backup weighting tested neutral (`49.6%`) | Nadam/AdamW distributed self-play (BT4 has uncertainty head, no KataGo-style optimistic policy or 3-ply MTP) | Faster convergence, blunder focus, and measurable self-play Elo gains |
| **GPU inference runtime** | PyTorch SDPA + custom Triton (`smolgen_attn_triton.py`); TensorRT FP16+REFIT (`trt_engine.py`, `23,089 l/s` @ `B=256`); native C++/CUDA engine (`cuda_engine/`, `25,110 l/s` @ `B=256`, `1,850 l/s` @ `B=1`, `0.08 s` in-place weight reload, `1.37x` live self-play speedup) | C++ CUTLASS fused MHA / TensorRT | Native CUDA engine beats compiled BF16 (`1.40x` at `B=256`, `>2.3x` at `B=1`) and TensorRT FP16 (`1.09x` at `B=256`, `2.49x` at `B=1`) |
| **Quantization tooling** | `INT8 QAT` + Hadamard rotations (`qat.py`, `top1=95.2%`, `3.6x` lower policy KL vs PTQ) | FP16 / INT8 backends | Ready for quantized deployment without accuracy collapse |
| **Tree search** | Rust batched MCTS with `c_puct=1.0, policy_temp=1.3` play defaults and optional `Q(s,a)`-FPU (`--q-head` / `--q-fpu-weight`) | C++ DAG search with transpositions + Syzygy tablebases | Zero-cost search tuning adds `+44 Elo` timed and `2.3x` wins vs FSF-10000n |
| **Next targets** | Clean `Q(s,a)`-FPU A/B isolation on `9.0`, `--los-bias` (exact LOS/X-Ray attention bias) screening, `INT8 QAT` in `cuda_engine`, multi-GPU self-play | Distributed scaling | Sharper tactical priors and faster self-play iterations |

Note: `9.0` (`31.0M`, `iter 523`) scored `+239 Elo` (`79.8%`, `144W/31D/25L`, 200g @ 800 sims) over `8.0`, and `+42 Elo` (`56.0%`, `88W/48D/64L`) over its earlier `9.0` checkpoint (`MTP+Opt`). With `c_puct=1.0, policy_temp=1.3` (`+44 Elo` over `1.745 / 1.0` in `10+0.15s` timed match), `9.0` scored `91.5%` (`+178/=10/-12`) vs `FSF-1000n` and `24.5%` (`+41/=16/-143`) vs `FSF-10000n` (`200g @ 800 sims`, `--tau 0`).

---

## 🛠️ Developer Guide: Structure, Build & Run

### Repository Layout

| Directory / File | Stack | Purpose |
|---|---|---|
| [`rust_engine/`](rust_engine) | Rust + PyO3 + C ABI | `src/lib.rs` (board, move gen, batched MCTS with `Q-head` FPU), `src/capi.rs` (C ABI for C++/NDK) |
| [`cuda_engine/`](cuda_engine) | C++17 + CUDA + cuDNN 9 + cuBLASLt | Native FP16 NHWC inference engine (`25,110 l/s` @ `B=256`, `1,850 l/s` @ `B=1`) |
| [`python_src/`](python_src) | Python + PyTorch | `model.py`, `train.py`, `mcts.py`, `qat.py`, `distill.py`, `eval.py`, `eval_timed.py`, `export_onnx.py`, `archive.py`, `gui.py` |
| [`native/`](native) | C++20 + Qt6 + ONNX Runtime | Desktop GUI (`src/`), `include/capablanca.h`, `CMakeLists.txt`, `install.sh`, `install.ps1`, `package-linux.sh` |
| [`mobile/`](mobile) | Kotlin + Compose + NDK | Android app (`app/src/main/cpp/` JNI bridge + mobile search) |
| [`tests/`](tests) | Python | Regression and QAT tests (`test_review_regressions.py`, `test_qat.py`) |
| [`assets/`](assets) | SVG / PNG / GIF | Elo progression charts, GUI screenshot, sample game GIF |

---

### 1. Rust Engine + Python Training

Requires **Python 3.10+**, **Rust** (`rustup.rs`), and an NVIDIA CUDA GPU for self-play training.

**Compile the Rust PyO3 module & run Rust tests:**
```bash
python -m venv venv
source venv/bin/activate
pip install maturin numpy torch

cd rust_engine
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release
cargo test --release
cd ..

python -c "import capablanca_engine; print('ok')"
```

**Start self-play training (`Release 9.0`, 31.0M):**
```bash
cd python_src
python -u train.py \
  --channels 384 --res-blocks 5 --transformer-blocks 5 --transformer-heads 12 --ffn-mult 4 \
  --swiglu --qk-norm --rmsnorm --no-qkv-bias --abs-pos-embed --wide-value --attn-policy --smolgen 128 \
  --ray-scan --legal-policy-mask --attack-head --hl-gauss-value \
  --optimistic-policy --policy-optimism 0.5 --value-error-head --mtp-head --no-future \
  --games 128 --mcts-batch 16 --selfplay-groups 2 --mcts-parallel-sims 8 \
  --simulations 600 --fast-simulations 600 --fast-sim-fraction 0.0 --no-playout-cap --c-puct 1.0 --policy-temp 1.3 \
  --temperature 0.9 --temperature-moves 12 --temperature-late 0.0 --no-entropy-temp-ctrl \
  --opening-plies 2 --batch-size 256 --train-steps 90 --blunder-replay-alpha 0.5 \
  --buffer-max 1000000 --buffer-min-to-train 120000 --lr 1e-5 --save-every 5 \
  --ema-start-iter 1 --ema-window-iters 10 --no-value-balance --value-q-weight 0.25 \
  --mlh-loss-weight 0.02 --park-tail --kld-min-sims-frac 0.75 \
  --resign-wdl-threshold 0.95 --resign-playthrough 0.05 --compile-inference default \
  --rust-eval-cache 131072 --checkpoint-dir checkpoints
```

**Export `.pth` to `.onnx` (use `--static-batch 16` for strict NPU compilers):**
```bash
python python_src/export_onnx.py weights.pth capablanca.onnx
```

---

### 2. Native C++20 / Qt6 GUI

Requires **Qt6 (6.5+)**, **CMake 3.21+**, **Rust**, and **ONNX Runtime** headers/libs (`ONNXRUNTIME_ROOT`):
```bash
cmake -S native -B /tmp/cb-gui -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/ort
cmake --build /tmp/cb-gui -j
/tmp/cb-gui/capablanca-gui
```

Headless screenshot / verification mode:
```bash
QT_QPA_PLATFORM=offscreen CB_SHOT_DELAY=8000 /tmp/cb-gui/capablanca-gui --shot /tmp/shot.png
```

---

### 3. Android APK

Requires **Android SDK** + **NDK** and compiled `libcapablanca_jni.so` (`arm64-v8a`):
```bash
cd mobile && ./gradlew assembleRelease
```

---

## 📜 License & Credits

GPL-3.0 (see [LICENSE](LICENSE)). Search and training ideas inspired by **Leela Chess Zero**, **KataGo**, and **Nibbler**; rule verification against **Fairy-Stockfish**.
