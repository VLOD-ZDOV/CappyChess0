#!/bin/bash
# Builds a static Qt6 (qtbase) and links the GUI against it, so the result is a
# single ~35 MB binary instead of an app plus a Qt installation.
#
# Why this is not trivial:
#  * distro Qt ships shared libraries only, so qtbase has to be built from
#    source once (~20-30 min with -j8, about 5 GB of disk);
#  * a static Qt needs its platform plugin linked in explicitly
#    (Qt6::QXcbIntegrationPlugin) — otherwise the app starts and dies with
#    "could not find or load the Qt platform plugin xcb";
#  * ONNX Runtime stays dynamic on purpose: its CUDA provider is dlopen-ed and
#    needs the NVIDIA libraries anyway, so the tiny binary plus
#    libonnxruntime.so is the smallest working shape.
#
# Usage: build-static.sh [jobs]
set -euo pipefail

JOBS=${1:-$(nproc)}
VER=6.12.1
QT_SRC=/tmp/cb-qt-src
QT_INSTALL=/tmp/cb-qt-static
APP_BUILD=/tmp/cb-gui-static
ROOT=$(cd "$(dirname "$0")/.." && pwd)

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }

say "qtbase $VER"
if [ ! -d "$QT_SRC" ]; then
  mkdir -p "$QT_SRC"
  curl -fL --progress-bar "https://download.qt.io/official_releases/qt/${VER%.*}/$VER/submodules/qtbase-everywhere-src-$VER.tar.xz" \
    -o /tmp/qtbase.tar.xz
  tar -xJf /tmp/qtbase.tar.xz -C "$QT_SRC" --strip-components=1
  rm -f /tmp/qtbase.tar.xz
fi

say "configure (static)"
cmake -S "$QT_SRC" -B "$QT_SRC/build" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_INSTALL_PREFIX="$QT_INSTALL" \
  -DBUILD_SHARED_LIBS=OFF \
  -DQT_BUILD_EXAMPLES=OFF -DQT_BUILD_TESTS=OFF -DQT_BUILD_BENCHMARKS=OFF \
  -DQT_FEATURE_opengl=OFF -DQT_FEATURE_glib=OFF -DQT_FEATURE_icu=OFF \
  -DQT_FEATURE_xcb=ON -DQT_FEATURE_xcb_xlib=OFF

say "build ($JOBS jobs)"
cmake --build "$QT_SRC/build" -j "$JOBS"
cmake --install "$QT_SRC/build"

say "app"
cmake -S "$ROOT/native" -B "$APP_BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="$QT_INSTALL" \
  -DONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-/tmp/opencode/ort}"
cmake --build "$APP_BUILD" -j "$JOBS"

strip --strip-unneeded "$APP_BUILD/capablanca-gui" || true
say "done: $APP_BUILD/capablanca-gui ($(du -h "$APP_BUILD/capablanca-gui" | cut -f1))"
echo "проверка: QT_QPA_PLATFORM=offscreen $APP_BUILD/capablanca-gui --shot /tmp/static.png"
