# Native CUDA inference engine (`capablanca_cuda`)

Standalone C++/CUDA shared library (`libcapablanca_cuda.so`) for low-latency batched neural network inference during MCTS self-play and evaluation. It executes the Release 9.0 architecture directly with cuBLASLt, cuDNN, fused CUDA kernels, and per-batch CUDA Graphs, avoiding Python dispatch overhead.

## What is here

| File | Purpose |
| --- | --- |
| `CMakeLists.txt` | CMake build configuration (CUDA Toolkit, cuBLASLt, cuDNN) |
| `include/capablanca_cuda.h` | C ABI (`cb_cuda_create`, `cb_cuda_infer_f32`, `cb_cuda_infer_device_f16`, `cb_cuda_reload_weights`) |
| `src/engine.cu` | Graph execution, scratch buffer management, CBW1 weight loader, CUDA Graph capture/replay |
| `src/kernels.cu` | Fused elementwise, RMSNorm, SwiGLU, Smolgen attention, ChessRayMix, and head kernels |
| `src/kernels.cuh` | Kernel launch declarations and shared tensor helpers |

## Build

Requires CMake 3.24+, CUDA Toolkit, and cuDNN development headers. Pass your GPU's SM architecture via `CUDA_ARCH` (for example `86`, `89`, `90`, or `120`):

```bash
cmake -S cuda_engine -B /tmp/cb-cuda-build \
      -DCMAKE_BUILD_TYPE=Release -DCUDA_ARCH=89
cmake --build /tmp/cb-cuda-build -j 8
```

## Usage from Python

1. Export a checkpoint to the binary `CBW1` weight format:
   ```bash
   python python_src/export_cuda_weights.py checkpoint.pth model.cbw1
   ```
2. Load it through `python_src/cuda_engine_wrapper.py` or pass `--cuda-engine` to `train.py` / `eval.py`:
   ```bash
   python python_src/eval.py net_a.pth net_b.pth --cuda-engine
   ```

## Design notes

- **Zero-copy device path:** `cb_cuda_infer_device_f16` reads FP16 board tensors directly from a caller-provided CUDA pointer on a caller stream.
- **In-place weight reload:** `cb_cuda_reload_weights` updates device weight buffers between self-play iterations without recapturing CUDA Graphs or reallocating workspace memory.
- **Multi-head outputs:** returns policy logits `(B, 7000)`, WDL logits `(B, 3)`, optional moves-left `(B,)`, value error `(B,)`, and Q-move `(B, 7000)`.
