#!/usr/bin/env bash
# Install an unpacked release: the binary (and, in the CUDA variants, the
# two ONNX Runtime libraries that must sit next to it) into ~/.local/bin,
# and the desktop entries. Run it from the unpacked directory.
#   PREFIX=/somewhere ./install.sh   installs into /somewhere/bin instead

set -euo pipefail
cd "$(dirname "$0")"

BIN_DIR="${PREFIX:-$HOME/.local}/bin"
DEST="$BIN_DIR/translate"
mkdir -p "$BIN_DIR"

for f in translate libonnxruntime_providers_*.so; do
    [[ -f "$f" ]] || continue
    # Move into place: copying over a running binary fails (text file busy).
    TMP="$(mktemp -u "$BIN_DIR/.$f.XXXXXX")"
    cp "$f" "$TMP"
    mv -f "$TMP" "$BIN_DIR/$f"
    echo "==> $BIN_DIR/$f"
done
chmod +x "$DEST"

APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS_DIR"
for f in translate.desktop translate-settings.desktop; do
    sed "s|@BIN@|$DEST|g" "$f" > "$APPS_DIR/$f"
done
if command -v update-desktop-database >/dev/null; then
    update-desktop-database -q "$APPS_DIR" || true
fi
echo "==> desktop entries -> $APPS_DIR"

case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) echo "note: $BIN_DIR is not on your PATH" ;;
esac
echo "==> done. Start with: translate   then: translate settings"
