#!/usr/bin/env bash
# Build a release tarball that runs on machines other than this one:
#   dist/translate-<version>-<variant>-x86_64-linux.tar.gz
#
#   packaging/dist.sh cpu        no GPU needed
#   packaging/dist.sh cuda       NVIDIA, RTX 20xx (Turing) and newer
#   packaging/dist.sh cuda-fa2   NVIDIA + FlashAttention 2, RTX 30xx and newer
#
# Unlike install.sh, nothing is tuned to the build machine: the CPU
# baseline is x86-64-v3 (AVX2: Haswell / Zen and newer) and the CUDA
# kernels target the oldest GPU generation the variant supports, not the
# GPU that happens to be installed. It builds in its own target directory,
# so it does not disturb an install.sh build.

set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT="${1:-}"
case "$VARIANT" in
    cpu) FEATURES=() ;;
    cuda) FEATURES=(--features cuda) ;;
    cuda-fa2) FEATURES=(--features flash-attn) ;;
    *)
        echo "usage: $0 cpu|cuda|cuda-fa2" >&2
        exit 2
        ;;
esac

export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=x86-64-v3"
if [[ "$VARIANT" != cpu ]]; then
    if [[ -d /opt/cuda/bin && ":$PATH:" != *":/opt/cuda/bin:"* ]]; then
        export PATH="/opt/cuda/bin:$PATH"
    fi
    # Compute capability the kernels are compiled for; newer GPUs run them.
    # 7.5 = Turing (the oldest CUDA 13 supports), 8.0 = Ampere (FA2's floor).
    if [[ "$VARIANT" == cuda-fa2 ]]; then
        export CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP:-80}"
    else
        export CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP:-75}"
    fi
    # nvcc processes at once. Most take ~3 GB of RAM, the largest
    # FlashAttention kernels 5-7 GB; see install.sh.
    export CUDAFORGE_THREADS="${CUDAFORGE_THREADS:-3}"
fi

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
NAME="translate-$VERSION-$VARIANT-x86_64-linux"
TARGET_DIR="${CARGO_TARGET_DIR:-target}/dist-$VARIANT"
STAGE="dist/$NAME"

echo "==> cargo build --release --locked ${FEATURES[*]}  (-> $TARGET_DIR)"
BUILD_MSGS="$(mktemp)"
trap 'rm -f "$BUILD_MSGS"' EXIT
cargo build --release --locked --target-dir "$TARGET_DIR" \
    --message-format=json-render-diagnostics "${FEATURES[@]}" > "$BUILD_MSGS"

rm -rf "$STAGE"
mkdir -p "$STAGE"
cp "$TARGET_DIR/release/translate" "$STAGE/translate"
strip "$STAGE/translate"

if [[ "$VARIANT" != cpu ]]; then
    # ONNX Runtime's CUDA provider: two shared libraries it loads from the
    # binary's directory. ort-sys's build-script message names where they are.
    ORT_DIR="$(grep '"reason":"build-script-executed"' "$BUILD_MSGS" \
        | grep '#ort-sys@' \
        | grep -o '"native=[^"]*"' | head -1 | sed 's/^"native=//; s/"$//' || true)"
    for lib in libonnxruntime_providers_shared.so libonnxruntime_providers_cuda.so; do
        if [[ -z "$ORT_DIR" || ! -f "$ORT_DIR/$lib" ]]; then
            echo "error: $lib not found (ort-sys dir: ${ORT_DIR:-?})" >&2
            exit 1
        fi
        cp "$ORT_DIR/$lib" "$STAGE/$lib"
    done
fi

cp README.md LICENSE "$STAGE/"
cp -r docs "$STAGE/docs" # the README links to these
cp packaging/translate.desktop packaging/translate-settings.desktop "$STAGE/"
cp packaging/install-release.sh "$STAGE/install.sh"
chmod +x "$STAGE/install.sh" "$STAGE/translate"

tar -C dist -czf "dist/$NAME.tar.gz" "$NAME"
( cd dist && sha256sum "$NAME.tar.gz" > "$NAME.tar.gz.sha256" )
echo "==> dist/$NAME.tar.gz ($(du -h "dist/$NAME.tar.gz" | cut -f1))"
