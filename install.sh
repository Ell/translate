#!/usr/bin/env bash
# Build release and install to ~/.cargo/bin/translate.
# Default: --features flash-attn (cuda + FA2). Override with --features
# "..." or --no-default-features for CPU.

set -euo pipefail

if [[ -d /opt/cuda/bin && ":$PATH:" != *":/opt/cuda/bin:"* ]]; then
    export PATH="/opt/cuda/bin:$PATH"
fi

# target-cpu=native lets rustc emit AVX2/AVX-512 for tokenizer/sampling
# glue. Free perf if you're building on the machine you'll run on.
export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=native"

# mistral.rs/candle compile a few hundred CUDA kernels on a cold build
# (~70 min), five crates at once, each running one nvcc per core by
# default; an nvcc can take ~3 GB of RAM, which swap-storms a 32 GB
# desktop. Three per crate keeps the peak manageable.
export CUDAFORGE_THREADS="${CUDAFORGE_THREADS:-3}"

FEATURES_ARGS=("--features" "flash-attn")
PASSTHROUGH=()

while (( "$#" )); do
    case "$1" in
        --features)
            FEATURES_ARGS=("--features" "$2")
            shift 2
            ;;
        --no-default-features)
            FEATURES_ARGS=("--no-default-features")
            shift
            ;;
        *)
            PASSTHROUGH+=("$1")
            shift
            ;;
    esac
done

DEST="${CARGO_HOME:-$HOME/.cargo}/bin/translate"
mkdir -p "$(dirname "$DEST")"

echo "==> cargo build --release ${FEATURES_ARGS[*]} ${PASSTHROUGH[*]}"
# JSON messages go to a file (diagnostics are still rendered on stderr) so
# we can find where ort-sys unpacked ONNX Runtime. Doesn't affect caching.
BUILD_MSGS="$(mktemp)"
trap 'rm -f "$BUILD_MSGS"' EXIT
cargo build --release --message-format=json-render-diagnostics \
    "${FEATURES_ARGS[@]}" "${PASSTHROUGH[@]}" > "$BUILD_MSGS"

# CUDA builds: ORT's CUDA EP is two shared libs that ORT dlopens from the
# binary's directory. ort-sys links from its download cache
# (~/.cache/dfbin/<target>/<hash>/); its build-script message names it.
ORT_DIR="$(grep '"reason":"build-script-executed"' "$BUILD_MSGS" \
    | grep '#ort-sys@' \
    | grep -o '"native=[^"]*"' | head -1 | sed 's/^"native=//; s/"$//' || true)"
DEST_DIR="$(dirname "$DEST")"
copied=0
for lib in libonnxruntime_providers_shared.so libonnxruntime_providers_cuda.so; do
    src="$ORT_DIR/$lib"
    [[ -n "$ORT_DIR" && -f "$src" ]] || continue
    copied=$((copied + 1))
    cmp -s "$src" "$DEST_DIR/$lib" && continue
    echo "==> installing $lib -> $DEST_DIR/"
    TMP="$(mktemp -u "$DEST_DIR/.$lib.XXXXXX")"
    cp "$src" "$TMP"
    mv -f "$TMP" "$DEST_DIR/$lib"
done
if (( copied < 2 )) && [[ "${FEATURES_ARGS[*]}" =~ cuda|cudnn|flash-attn ]]; then
    echo "==> warning: ORT CUDA provider libs not found (ort-sys dir: ${ORT_DIR:-?}); OCR will run on CPU" >&2
fi

echo "==> installing target/release/translate -> $DEST"
# `mv` over a running binary replaces the inode; `cp` would fail (text file busy).
TMP="$(mktemp -u "$(dirname "$DEST")/.translate.XXXXXX")"
cp target/release/translate "$TMP"
chmod +x "$TMP"
mv -f "$TMP" "$DEST"

# Desktop entries (launcher with actions + a Settings entry), pointing at
# the installed binary.
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
mkdir -p "$APPS_DIR"
for f in packaging/*.desktop; do
    sed "s|@BIN@|$DEST|g" "$f" > "$APPS_DIR/$(basename "$f")"
done
if command -v update-desktop-database >/dev/null; then
    update-desktop-database -q "$APPS_DIR" || true
fi
echo "==> installed desktop entries -> $APPS_DIR"

echo "==> done. $(${DEST} --version 2>/dev/null || echo "$DEST")"
echo "    $(file "$DEST" | head -1)"
