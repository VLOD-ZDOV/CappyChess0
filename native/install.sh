#!/usr/bin/env bash
# One-line install of the native Capablanca GUI.
#
#   curl -fsSL https://raw.githubusercontent.com/VLOD-ZDOV/CappyChess0/main/native/install.sh | bash
#
# Installs into ~/.local/share/capablanca (override with CAPABLANCA_HOME),
# links ~/.local/bin/capablanca, and leaves the network to the GUI: it downloads
# the newest .onnx itself. No root, no Python, no compilation.
set -euo pipefail

REPO="VLOD-ZDOV/CappyChess0"
DEST="${CAPABLANCA_HOME:-$HOME/.local/share/capablanca}"
BIN_DIR="$HOME/.local/bin"
ASSET_NAME="capablanca-gui-REPLACE-linux-x64.tar.zst"

say()  { printf '\033[1m%s\033[0m\n' "$*"; }
fail() { printf '\033[31m%s\033[0m\n' "$*" >&2; exit 1; }

command -v curl >/dev/null || fail "нужен curl"
command -v tar  >/dev/null || fail "нужен tar"

# Qt6 is a system dependency: the distro build integrates with the desktop and
# is patched, unlike a bundled copy.
if command -v pacman >/dev/null; then
  pacman -Qq qt6-base >/dev/null 2>&1 || say "не найден Qt6: sudo pacman -S qt6-base"
elif command -v apt-get >/dev/null; then
  dpkg -s qt6-base-dev >/dev/null 2>&1 || say "не найден Qt6: sudo apt install qt6-base-dev"
fi

say "Ищу последний релиз…"
TAG=$(curl -fsSL "https://api.github.com/repos/$REPO/releases/latest" \
      | sed -n 's/.*"tag_name"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' | head -1)
[ -n "$TAG" ] || fail "не удалось узнать тег последнего релиза (GitHub API недоступен?)"

ASSET="${ASSET_NAME/REPLACE/$TAG}"
URL="https://github.com/$REPO/releases/download/$TAG/$ASSET"
say "Релиз $TAG → $ASSET"

WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
curl -fL --progress-bar "$URL" -o "$WORK/app.tar.zst" \
  || fail "в релизе $TAG нет $ASSET — сборки для Linux пока не опубликованы"

mkdir -p "$DEST"
rm -rf "${DEST:?}/"*
tar --zstd -xf "$WORK/app.tar.zst" -C "$DEST"
chmod +x "$DEST/capablanca-gui"

mkdir -p "$BIN_DIR"
ln -sf "$DEST/capablanca-gui" "$BIN_DIR/capablanca"

# Desktop entry so the app shows up in the launcher.
APPS="$HOME/.local/share/applications"
mkdir -p "$APPS"
cat > "$APPS/capablanca-gui.desktop" <<EOF
[Desktop Entry]
Type=Application
Name=Capablanca AI
Comment=Анализ партий и игра против сети Capablanca
Exec=$DEST/capablanca-gui
Icon=applications-games
Terminal=false
Categories=Game;BoardGame;
EOF

say "Готово: $DEST"
say "Запуск: capablanca   (если ~/.local/bin не в PATH, вызовите $DEST/capablanca-gui)"
say "Сеть GUI скачает сам: вкладка «Настройки» → «Скачать последнюю с GitHub»"
