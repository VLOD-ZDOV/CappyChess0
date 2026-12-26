# Android app (`mobile`)

Native Android application for 10x8 Capablanca Chess and Gothic Chess built with Kotlin, Jetpack Compose, ONNX Runtime Mobile, and the shared Rust rules engine through JNI.

## Features

- **Play & analysis:** offline MCTS evaluation and play against downloaded `.onnx` neural networks (Release 9.0 compatible).
- **Opening Explorer & Theory:** 10-ply opening book tree plus 54 verified opening theory lines (38 Capablanca + 16 Gothic) filtered by `Main / Attack / Defense / Traps`, with live opening detection.
- **Board Editor:** interactive 10x8 position editor with FEN import/export and validation.
- **Game Review & Archive:** move-by-move accuracy graph, blunder/best-move annotations, and local game archive browsing.
- **Local Multiplayer:** peer-to-peer games over Wi-Fi LAN and Bluetooth.
- **In-app Updates:** downloads networks and signed APK updates directly from GitHub Releases.

## What is here

| Path | Purpose |
| --- | --- |
| `app/src/main/cpp/` | C++17 JNI bridge (`jni_bridge.cpp`), mobile MCTS (`search_mobile.*`), and Rust C ABI wrapper (`engine.*`) |
| `app/src/main/java/.../MainActivity.kt` | Activity entry point, navigation, and safe clipboard wrapper |
| `app/src/main/java/.../AppController.kt` | Central UI state, game lifecycle, engine loop, and archive hooks |
| `app/src/main/java/.../AppUpdater.kt` | GitHub Releases network and APK updater |
| `app/src/main/java/.../engine/` | `NativeEngine`, `OnnxEvaluator`, `MctsController`, `OpeningBookManager`, `OpeningTheory` (54 lines) |
| `app/src/main/java/.../ui/` | Compose screens: `PlayScreen`, `AnalysisScreen`, `OpeningsScreen`, `BoardEditorScreen`, `GameReviewScreen`, `ArchiveScreen`, `SettingsScreen`, `BoardView`, `EvalWidgets`, `Theme` |
| `app/src/main/java/.../multiplayer/` | `WifiLanTransport`, `BluetoothTransport`, and wire protocol |
| `app/src/main/java/.../archive/` | Local PGN/JSON game archive storage |

## Build (`arm64-v8a`)

Requires JDK 17, Android SDK (API 35), Android NDK, Gradle 8.14+, and the Rust `aarch64-linux-android` target.

1. Compile the Rust rules engine static library for `aarch64-linux-android`:
   ```bash
   CARGO_TARGET_DIR=/tmp/cargo-android \
   cargo build --release --target aarch64-linux-android \
     --no-default-features --features capi \
     --manifest-path rust_engine/Cargo.toml
   ```
2. Build `libcapablanca_jni.so` via CMake with the Android NDK toolchain and place it under `/tmp/cb-android-libs/arm64-v8a/` (configured in `app/build.gradle.kts`):
   ```bash
   cmake -S mobile/app/src/main/cpp -B /tmp/cb-android-jni \
     -DCMAKE_TOOLCHAIN_FILE="$ANDROID_NDK_HOME/build/cmake/android.toolchain.cmake" \
     -DANDROID_ABI=arm64-v8a -DANDROID_PLATFORM=android-26 \
     -DCMAKE_BUILD_TYPE=Release \
     -DRUST_ENGINE_LIB=/tmp/cargo-android/aarch64-linux-android/release/libcapablanca_engine.a
   cmake --build /tmp/cb-android-jni -j 8
   mkdir -p /tmp/cb-android-libs/arm64-v8a
   cp /tmp/cb-android-jni/libcapablanca_jni.so /tmp/cb-android-libs/arm64-v8a/
   ```
3. Build the APK with Gradle:
   ```bash
   cd mobile
   gradle :app:assembleRelease
   ```

Signing properties (`YAFM_STORE_FILE`, `YAFM_STORE_PASSWORD`, `YAFM_KEY_ALIAS`) are optional; if omitted, release builds fall back to the debug keystore.
