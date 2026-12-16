#!/usr/bin/env bash
# Build the Windows CPU release zip on Linux, with cargo-xwin:
#   dist/translate-<version>-cpu-x86_64-windows.zip
#
#   packaging/dist-windows.sh
#
# Needs cargo-xwin (`cargo install --locked cargo-xwin`), clang, lld, nasm
# and zip. The first run downloads the Windows SDK and CRT into cargo-xwin's
# cache. Like dist.sh, the CPU baseline is x86-64-v3 (AVX2), and it builds
# in its own target directory. packaging/dist-windows.ps1 is the same build
# on a Windows machine.
#
# The exe needs the Visual C++ runtime DLLs, and Linux has no copy of them.
# VCRT_DIR=<folder> puts the four DLLs from that folder into the zip, for
# example the x64/Microsoft.VC143.CRT folder of a Visual Studio install.
# Without it the zip needs the Visual C++ Redistributable on the machine.

set -euo pipefail
cd "$(dirname "$0")/.."

TRIPLE=x86_64-pc-windows-msvc
for tool in cargo-xwin zip; do
    if ! command -v "$tool" >/dev/null; then
        echo "error: $tool not found" >&2
        exit 1
    fi
done

VCRT_DLLS=(vcruntime140.dll vcruntime140_1.dll msvcp140.dll msvcp140_1.dll)
if [[ -n "${VCRT_DIR:-}" ]]; then
    for dll in "${VCRT_DLLS[@]}"; do
        if [[ ! -f "$VCRT_DIR/$dll" ]]; then
            echo "error: $dll not found in VCRT_DIR ($VCRT_DIR)" >&2
            exit 1
        fi
    done
fi

export RUSTFLAGS="${RUSTFLAGS:-} -C target-cpu=x86-64-v3"

VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
NAME="translate-$VERSION-cpu-x86_64-windows"
TARGET_DIR="${CARGO_TARGET_DIR:-target}/dist-windows-cpu"
STAGE="dist/$NAME"

# The SDK in cargo-xwin's cache has directml.lib and pathcch.lib, but the
# prebuilt ONNX Runtime asks for DirectML.lib and PathCch.lib. Linux file
# names are case sensitive, so link the spelling it asks for.
SDK_UM="$(cargo xwin env --target "$TRIPLE" \
    | sed -n 's/^export LIB="\(.*\)";$/\1/p' | tr ';' '\n' | grep '/sdk/lib/um/' | head -1)"
if [[ ! -d "$SDK_UM" ]]; then
    echo "error: Windows SDK libraries not found (cargo xwin env: ${SDK_UM:-?})" >&2
    exit 1
fi
LIBCASE="$TARGET_DIR/libcase"
mkdir -p "$LIBCASE"
ln -sfn "$SDK_UM/directml.lib" "$LIBCASE/DirectML.lib"
ln -sfn "$SDK_UM/pathcch.lib" "$LIBCASE/PathCch.lib"
export LIB="$(realpath "$LIBCASE")${LIB:+;$LIB}"

echo "==> cargo xwin build --release --locked --no-default-features  (-> $TARGET_DIR)"
cargo xwin build --release --locked --no-default-features \
    --target "$TRIPLE" --target-dir "$TARGET_DIR"

rm -rf "$STAGE" "dist/$NAME.zip"
mkdir -p "$STAGE"
cp "$TARGET_DIR/$TRIPLE/release/translate.exe" "$STAGE/translate.exe"
if [[ -n "${VCRT_DIR:-}" ]]; then
    for dll in "${VCRT_DLLS[@]}"; do
        cp "$VCRT_DIR/$dll" "$STAGE/"
    done
fi
cp README.md LICENSE "$STAGE/"
cp -r docs "$STAGE/docs" # the README links to these

( cd dist && zip -qr "$NAME.zip" "$NAME" )
( cd dist && sha256sum "$NAME.zip" > "$NAME.zip.sha256" )
echo "==> dist/$NAME.zip ($(du -h "dist/$NAME.zip" | cut -f1))"
if [[ -z "${VCRT_DIR:-}" ]]; then
    echo "note: this zip has no C++ runtime. It needs the Visual C++ Redistributable (x64) on the machine."
fi
