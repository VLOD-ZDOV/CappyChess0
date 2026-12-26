# Python training, MCTS, and tools (`python_src`)

Core training pipeline, neural network definitions, batched MCTS search, distillation, quantization-aware training (QAT), evaluation harnesses, and game archive utilities.

## What is here

### Model & inference
| File | Purpose |
| --- | --- |
| `model.py` | `CapablancaNet`: hybrid ResNet + Transformer (`Smolgen`, `ChessRayMix`, `RMSNorm`, `SwiGLU`, `QK-Norm`, attention policy, WDL/MLH/value-error/Q-move heads, optional `--los-bias`) |
| `mcts.py` | Batched MCTS with transposition merging, tree reuse, virtual loss, FPU reduction, KLD early stopping, and optimistic policy targets |
| `ray_scan_triton.py` | Fused Triton kernel for `ChessRayMix` (4-axis orthogonal + diagonal ray mixing) |
| `smolgen_attn_triton.py` | Triton attention helper for Smolgen dynamic bias |
| `cuda_engine_wrapper.py` | `ctypes` wrapper around `cuda_engine` (`libcapablanca_cuda.so`) |
| `onnx_engine.py`, `trt_engine.py` | ONNX Runtime and TensorRT inference backends |
| `export_onnx.py` | Export `.pth` checkpoints (including `:ema` weights and `--static-batch` for NPUs) to `.onnx` |
| `export_cuda_weights.py` | Export `.pth` checkpoints to `CBW1` binary weights for `cuda_engine` |

### Training, distillation & QAT
| File | Purpose |
| --- | --- |
| `train.py` | Main AlphaZero self-play + replay buffer + Muon/AdamW training loop (supports Capablanca and Gothic) |
| `distill.py` | Knowledge distillation from a larger teacher or replay archive into compact student nets |
| `qat.py` | Fake-quantized INT8/INT4 QAT wrappers (`QATLinear`, `QATConv2d`) and ONNX Q/DQ export |
| `train_with_fsf.py`, `bootstrap_policy.py` | Fairy-Stockfish assisted training and policy warm-start |
| `compile_cache.py`, `gpu_stability.py` | Persistent `torch.compile` / Triton cache setup and GPU stability utilities |
| `buffer_io.py`, `check_buffer.py`, `slim_checkpoints.py` | Replay buffer chunk I/O, integrity checks, and checkpoint pruning |

### Evaluation, play & archives
| File | Purpose |
| --- | --- |
| `eval.py`, `eval_timed.py` | Fixed-node and timed head-to-head network matches (color-reversed book openings) |
| `fsf_ladder.py`, `play_fsf.py`, `fsf_integration.py` | Fairy-Stockfish Largeboard NNUE benchmarks and UCI wrapper |
| `play_cli.py`, `play_timed.py`, `gui.py` | Terminal play and legacy Python GUI |
| `archive.py`, `archive_to_samples.py`, `ask_archive.py`, `game_stats.py` | Compact binary game archiving, dataset conversion, and archive statistics |
| `books/balanced_8ply.txt`, `gen_eval_book.py`, `gen_book4.py`, `import_book.py`, `import_pgn.py` | Opening books and PGN/book importers |

## Setup

Install Python dependencies and compile the Rust engine first:

```bash
pip install -r python_src/requirements.txt
(cd rust_engine && PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 maturin develop --release)
```

## Common commands

### Run self-play training (Release 9.0 profile)

```bash
python python_src/train.py \
  --channels 384 --res-blocks 5 --transformer-blocks 5 --transformer-heads 8 --ffn-mult 2 \
  --smolgen-dim 128 --ray-scan --rms-norm --qk-norm --swiglu --attn-policy --abs-pos-embed \
  --wide-value --value-error-head --opt-policy --q-move-head --aux-heads --moves-left \
  --optimizer muon --simulations 400 --games 256 --mcts-batch 256 --batch-size 512 \
  --train-steps 200 --lr 2e-4 --compile
```

### Evaluate two checkpoints

```bash
python python_src/eval.py cand.pth:ema base.pth:ema \
  --games 200 --sims 800 --openings python_src/books/balanced_8ply.txt --c-puct 1.0
```

### Export to ONNX (for desktop GUI & Android)

```bash
python python_src/export_onnx.py checkpoint.pth:ema capablanca.onnx
```
