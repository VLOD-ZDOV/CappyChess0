# Native Qt6 frontend

C++20 + Qt6 Widgets frontend for the Capablanca network. It replaces the Python
GUI for end users: one native binary, no Python, no PyTorch. The rules come from
the same Rust engine the training loop uses (through a small C ABI), and the
search is a port of `gui.py:SearchThread`, so analysis results match.

## What is here

| File | Purpose |
| --- | --- |
| `src/main.cpp` | entry point, theme, headless `--shot` mode |
| `src/mainwindow.*` | tabs, search control, play modes, settings, CUDA status |
| `src/boardwidget.*` | 10x8 board, Merida (PyChess) SVG & Unicode piece styles, arrows, clicks |
| `src/fsf_engine.*` | persistent UCI driver for Fairy-Stockfish 14 LB + NNUE (Capablanca & Gothic) |
| `src/analysispanel.*` | ranked move list (MCTS & Stockfish MultiPV/cp/WDL), eval bar |
| `src/archive.*`, `src/archivepanel.*` | self-play archive loader, opening book, game browser |
| `src/openingtheory.*`, `src/theorypanel.*` | 54-entry Capablanca & Gothic opening theory tab with category filters and live detection |
| `src/cudadialog.*` | CUDA discovery diagnostics, 1-click ORT CUDA provider download, official CUDA 12 / cuDNN 9 links |
| `src/search.*` | MCTS: transposition merging, tree reuse, virtual loss |
| `src/net.*` | ONNX Runtime session, CUDA/NPU discovery & preloading, batched inference |
| `src/engine.*` | RAII wrapper over `include/capablanca.h` |
| `src/netsync.*` | GitHub Releases `.onnx` / app updater and ONNX Runtime CUDA provider downloader |
| `src/trainertab.*` | training dashboard: presets, live log, loss chart |
| `include/capablanca.h` | C ABI, mirrored by `rust_engine/src/capi.rs` |
| `install.sh`, `install.ps1` | one-line installers (release bundle) |
| `package-linux.sh` | builds the release directory |

## Build (Linux)

Qt6 (6.5+, `Widgets`, `Network`, `Svg`), CMake 3.21+, a Rust toolchain and ONNX Runtime headers/library.

```bash
# ONNX Runtime: the NuGet package ships headers + libs
curl -fLo ort.nupkg https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime.gpu.linux/1.24.4/microsoft.ml.onnxruntime.gpu.linux.1.24.4.nupkg
unzip -q ort.nupkg 'buildTransitive/native/include/*' 'runtimes/linux-x64/native/*'
# then point CMake at a directory with include/ and lib/

cmake -S native -B /tmp/cb-gui -DCMAKE_BUILD_TYPE=Release \
      -DONNXRUNTIME_ROOT=/path/to/ort
cmake --build /tmp/cb-gui -j4
/tmp/cb-gui/capablanca-gui
```

CMake runs `cargo build --release --no-default-features --features capi` for the
engine. The `python` feature (pyo3) must stay off: otherwise the static library
references Python symbols and the binary cannot link.

The GUI looks for the network in this order: `capablanca.onnx` next to the
binary, the path saved in the settings, then the download button on the
Settings tab.

## Headless checks

```bash
QT_QPA_PLATFORM=offscreen CB_SHOT_DELAY=8000 ./capablanca-gui --shot /tmp/shot.png
QT_QPA_PLATFORM=offscreen ./capablanca-gui --tab training --shot /tmp/train.png
```

`--tab analysis|training|settings` selects the main tab, `--rtab analysis|book|archive|theory` selects the right-hand panel tab, `--cuda-dialog` opens the CUDA setup dialog, `CB_SHOT_DELAY` waits that many milliseconds (needed when the first search has to run), and the process exits after saving the window. `--download-net` and `--train-run` trigger the two long-running actions without a click.

## Packaging

```bash
native/package-linux.sh /tmp/cb-gui /tmp/cb-bundle   # ~27 MB, WITH_CUDA=1 adds ~330 MB
tar --zstd -cf capablanca-gui-<tag>-linux-x64.tar.zst -C /tmp/cb-bundle .
```

Qt6 is a system dependency on Linux; Windows packaging (`package-windows.ps1`,
not written yet) has to run `windeployqt` and ship the DLLs.

## Open items

- PGN/JSON game export (`save_pgn` / file dialog) is not added yet (loading `.pgn`/`.txt` is supported).
- The CUDA provider requires a matching ONNX Runtime + CUDA pair; when CUDA is selected explicitly without a working provider, net loading fails and reports the error instead of silently falling back to CPU.
- The first CUDA search on a new GPU compiles kernels for up to a minute; the
  status bar says so instead of pretending the app froze.

## CUDA discovery and setup

The GUI automatically searches for NVIDIA drivers, CUDA 12 runtime libraries, cuDNN 9, and the ONNX Runtime CUDA provider across standard OS directories, `CUDA_PATH` / `CUDNN_PATH`, local app cache, an optional custom folder, and any Python `venv` configured on the Training tab.

- If an NVIDIA GPU is detected while CUDA components are missing (for example, when only CUDA 13 is installed system-wide or the Linux release bundle omits `libonnxruntime_providers_cuda.so`), the app shows a setup dialog in **Settings** (and once on startup unless dismissed).
- The dialog can download and extract the matching ONNX Runtime `1.24.4` CUDA provider automatically and links directly to the official NVIDIA CUDA 12 and cuDNN 9 downloads.

## NPU (Intel Core Ultra / AMD Ryzen AI)

The device selector includes `NPU (auto)`, `NPU Intel (OpenVINO)`, and `NPU AMD (VitisAI)` (or CLI flags `--npu` / `--device npu-intel|npu-amd`). In `auto` mode the backend order is `CUDA → Intel NPU → AMD NPU → CPU`.

- **Intel Core Ultra NPU**: uses ONNX Runtime `OpenVINOExecutionProvider` (`device_type=NPU`, `precision=FP16`, disk `cache_dir`). Requires an ONNX Runtime build with OpenVINO EP and the Intel NPU driver.
- **AMD Ryzen AI NPU (XDNA / XDNA 2)**: uses ONNX Runtime `VitisAIExecutionProvider` (`cacheDir` + `cacheKey`). Requires AMD Ryzen AI Software / VitisAI EP and `vaip_config.json` (discovered via `CAPABLANCA_VAIP_CONFIG`, `VAIP_CONFIG`, `RYZEN_AI_INSTALLATION_PATH`, next to the `.onnx`, or in the working directory).
- **Batching & static export**: NPU sessions default to static batch `16` (override with `CAPABLANCA_NPU_CACHE` for cache location and `CAPABLANCA_NPU_BATCH` for batch size); `Net::infer` pads/chunks larger or smaller batches automatically. For stricter NPU compilers, export a static-shape graph with:
  ```bash
  python python_src/export_onnx.py <checkpoint.pth[:ema]> model_npu.onnx --static-batch 16
  ```
- **Packaging note**: standard `microsoft.ml.onnxruntime.gpu` NuGet packages ship CPU + CUDA only; NPU execution requires swapping in an OpenVINO or Ryzen AI ONNX Runtime build/provider library.
