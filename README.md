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

## 📦 Components

| Component | Stack | Role |
|---|---|---|
| [`rust_engine/`](rust_engine) | Rust + PyO3 + C ABI | Legal move generation, board rules, batched MCTS |
| [`python_src/`](python_src) | Python + PyTorch | Self-play trainer, replay buffer, archive, evaluation |
| [`native/`](native) | C++20 + Qt6 + ONNX Runtime | Native desktop GUI (analysis, play, training dashboard) |
| [`mobile/`](mobile) | Kotlin + Compose + NDK | Android app (CPU / NNAPI / QNN / NeuroPilot + LAN/BT) |

---

## ♟️ Rules in 30 Seconds

Board size is **10×8** (files `a`–`j`, ranks `1`–`8`), starting rank `R N A B Q K B C N R` (king on `f1` / `f8`):

| Piece | Movement |
|---|---|
| **A** — Archbishop | Bishop + Knight |
| **C** — Chancellor | Rook + Knight |

**Castling moves the king three squares:**
- Kingside: `f1` → `i1` (`f1i1`), rook `j1` → `h1`
- Queenside: `f1` → `c1` (`f1c1`), rook `a1` → `d1`

Moves use UCI notation (`e2e4`), with promotions `q`, `r`, `b`, `n`, `a`, `c` (e.g. `e7e8a`).

---

## 🧠 Network & Training

- **Architecture:** Hybrid ResNet + Transformer (`384ch`, 10 residual + 10 transformer blocks, 12 heads, SwiGLU, RMSNorm, QK-Norm, RoPE/RPB, bilinear attention policy head over 7000 actions, WDL + MLH + future heads).
- **Playing Distillate:** `384ch` 5+5 FFN×2 (~21.6M params) — half the size, 2× faster inference, stronger in match play than the teacher.
- **Training Pipeline:** Rust batched MCTS with tree reuse, virtual loss, proven endgame bounds, playout cap randomization, KLD early exit, Q-blended WDL targets, and a bit-packed game archive.

---

## 🛠️ Build from Source

### 1. Rust Engine + Python Training
Requires **Python 3.10+**, **Rust** (`rustup.rs`), and an NVIDIA CUDA GPU for self-play training.

```bash
python -m venv venv
source venv/bin/activate
pip install maturin numpy torch

cd rust_engine
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release
cd ..

python -c "import capablanca_engine; print('ok')"
```

**Start self-play training:**
```bash
cd python_src
python -u train.py \
  --channels 384 --res-blocks 10 --transformer-blocks 10 --transformer-heads 12 --ffn-mult 4 \
  --swiglu --qk-norm --rmsnorm --no-qkv-bias --abs-pos-embed --wide-value --attn-policy \
  --games 784 --mcts-batch 16 --selfplay-groups 2 --mcts-parallel-sims 8 \
  --simulations 600 --fast-simulations 100 --batch-size 512 --train-steps 160 \
  --buffer-max 1000000 --lr 2e-4 --value-q-weight 0.25 --no-value-balance \
  --resign-wdl-threshold 0.95 --compile-inference default --checkpoint-dir checkpoints
```

**Export `.pth` to `.onnx`:**
```bash
python python_src/export_onnx.py weights.pth capablanca.onnx
```

### 2. Native C++20 / Qt6 GUI
Requires **Qt6 (6.5+)**, **CMake 3.21+**, **Rust**, and **ONNX Runtime** headers/libs (`ONNXRUNTIME_ROOT`):
```bash
cmake -S native -B /tmp/cb-gui -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/path/to/ort
cmake --build /tmp/cb-gui -j
/tmp/cb-gui/capablanca-gui
```

### 3. Android APK
Requires **Android SDK** + **NDK** and compiled `libcapablanca_jni.so` (`arm64-v8a`):
```bash
cd mobile && ./gradlew assembleRelease
```

---

## 📜 License & Credits

GPL-3.0 (see [LICENSE](LICENSE)). Search and training ideas inspired by **Leela Chess Zero**, **KataGo**, and **Nibbler**; rule verification against **Fairy-Stockfish**.
