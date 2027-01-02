#!/bin/bash
# Bundles the native GUI: the binary plus ONNX Runtime, wired with an rpath so
# the app starts from any directory.
#
# Qt6 is a system dependency on Linux (distro package, ~40 MB) — bundling it
# would mean shipping the whole Qt stack and its plugins, and distro Qt is both
# patched and better integrated with the desktop. Windows packaging copies the
# Qt DLLs instead; see package-windows.ps1.
#
# Usage: package-linux.sh [build-dir] [output-dir]
set -euo pipefail

BUILD=${1:-/tmp/opencode/native-build}
OUT=${2:-$BUILD/bundle}
NAME=capablanca-gui

[ -x "$BUILD/$NAME" ] || { echo "нет $BUILD/$NAME — сначала соберите проект" >&2; exit 1; }
command -v patchelf >/dev/null || { echo "нужен patchelf" >&2; exit 1; }

rm -rf "$OUT"
mkdir -p "$OUT/lib"
cp "$BUILD/$NAME" "$OUT/"

# Only third-party libraries travel with the app; everything under /usr/lib is
# the system's business.
LD_LIB_PATH="$BUILD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
LD_LIBRARY_PATH="$LD_LIB_PATH" ldd "$BUILD/$NAME" | awk '{print $3}' | while read -r lib; do
  [ -n "$lib" ] && [ -f "$lib" ] || continue
  case "$lib" in
    /usr/lib/*|/lib/*|/lib64/*) continue ;;
    *ld-linux*) continue ;;                # never ship the dynamic loader
  esac
  cp -L "$lib" "$OUT/lib/"
done

# The execution providers are dlopen-ed, so ldd never lists them; without them
# the session silently falls back to a very slow reference path.
ORT_DIR=$(LD_LIBRARY_PATH="$LD_LIB_PATH" ldd "$BUILD/$NAME" | awk '/libonnxruntime\.so/{print $3; exit}')
if [ -n "${ORT_DIR:-}" ]; then
  ORT_DIR=$(dirname "$ORT_DIR")
  cp -L "$ORT_DIR"/libonnxruntime_providers_shared.so "$OUT/lib/" 2>/dev/null || true
  for f in "$ORT_DIR"/libonnxruntime_providers_openvino.so "$ORT_DIR"/libonnxruntime_providers_vitisai.so; do
    [ -e "$f" ] && cp -L "$f" "$OUT/lib/" || true
  done
  # The GPU provider is 300 MB and still needs the user's CUDA libraries, so it
  # stays out of the default bundle; WITH_CUDA=1 builds the full one.
  if [ "${WITH_CUDA:-0}" = "1" ]; then
    for f in "$ORT_DIR"/libonnxruntime_providers_cuda.so "$ORT_DIR"/libonnxruntime_providers_tensorrt.so; do
      [ -e "$f" ] && cp -L "$f" "$OUT/lib/" || true
    done
  fi
fi

if ! ls "$OUT/lib"/libonnxruntime.so* >/dev/null 2>&1; then
  echo "ОШИБКА: libonnxruntime.so* не попала в $OUT/lib" >&2
  exit 1
fi

patchelf --set-rpath '$ORIGIN/lib' "$OUT/$NAME"

cat > "$OUT/README.txt" <<'EOF'
Capablanca GUI (native Qt6 frontend)

Запуск:   ./capablanca-gui
Сеть:     вкладка «Настройки» → «Скачать последнюю с GitHub»
Требуется: Qt6 (qt6-base, qt6-svg), драйвер NVIDIA — по желанию

Обучение (вкладка «Тренировка») требует отдельного окружения с PyTorch
и каталога python_src из репозитория.
EOF

du -sh "$OUT" | cut -f1 | xargs -I{} echo "готово: $OUT ({})"
