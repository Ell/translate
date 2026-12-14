#!/usr/bin/env bash
# Build the CUDA release tarball on this machine, in a container, and attach
# it to the draft GitHub release of a tag.
#
#   packaging/release-cuda.sh v0.2.0        build the tag, upload to its release
#   packaging/release-cuda.sh --no-upload   build the working tree, upload nothing
#
# Why here and not on GitHub: the CUDA build compiles a few hundred GPU
# kernels with nvcc, and the worst of them take several GB of RAM each. The
# hosted runner a private repository gets (2 CPUs, 8 GB) cannot do that in
# its time limit. The GitHub workflow builds the CPU tarball and creates the
# draft release; this adds the CUDA tarball to it.
#
# The container is the same Ubuntu the CPU tarball is built on, so both need
# the same glibc. Nothing has to be installed here except Docker and gh.
#
# Everything slow is kept between runs in a cache directory
# (~/.cache/translate-release, or $TRANSLATE_RELEASE_CACHE):
#   cuda-objects/  the compiled kernels. They are reused by content hash, so
#                  they are rebuilt only when mistral.rs, the CUDA image or
#                  the GPU generation changes - not for a new Rust compiler
#                  or a change to this project.
#   target/        the cargo build
#   cargo/ rustup/ cudaforge/   downloads and the Rust toolchain
# The first build takes about 80 minutes on a 16-core machine. With the
# kernels cached, a full rebuild of everything else (a new Rust compiler)
# takes about 13, and a run with nothing to rebuild under a minute.
#
# Environment:
#   CUDA_IMAGE         base image (default nvidia/cuda:13.3.1-devel-ubuntu24.04)
#   CUDA_COMPUTE_CAP   GPU generation the kernels target (default: dist.sh's)
#   CUDAFORGE_THREADS  nvcc processes at once (default 3; each can peak at
#                      5-7 GB of RAM on the FlashAttention kernels)
#   DOCKER             container command (default docker)

set -euo pipefail
cd "$(dirname "$0")/.."

VARIANT=cuda-fa2
UPLOAD=1
TAG=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --no-upload) UPLOAD=0 ;;
        --variant)
            VARIANT="${2:-}"
            shift
            ;;
        -h | --help)
            sed -n '2,/^$/s/^# \{0,1\}//p' "$0"
            exit 0
            ;;
        -*)
            echo "unknown option: $1" >&2
            exit 2
            ;;
        *) TAG="$1" ;;
    esac
    shift
done

case "$VARIANT" in
    cuda) DEFAULT_CAP=75 ;;
    cuda-fa2) DEFAULT_CAP=80 ;;
    *)
        echo "--variant must be cuda or cuda-fa2" >&2
        exit 2
        ;;
esac

DOCKER="${DOCKER:-docker}"
CUDA_IMAGE="${CUDA_IMAGE:-nvidia/cuda:13.3.1-devel-ubuntu24.04}"
CAP="${CUDA_COMPUTE_CAP:-$DEFAULT_CAP}"
THREADS="${CUDAFORGE_THREADS:-3}"
CACHE="${TRANSLATE_RELEASE_CACHE:-${XDG_CACHE_HOME:-$HOME/.cache}/translate-release}"
VERSION="$(sed -n 's/^version = "\(.*\)"/\1/p' Cargo.toml | head -1)"
NAME="translate-$VERSION-$VARIANT-x86_64-linux"

command -v "$DOCKER" > /dev/null || { echo "error: $DOCKER not found" >&2; exit 1; }

if [[ $UPLOAD -eq 1 ]]; then
    # What gets uploaded has to be exactly what the tag names.
    [[ -n "$TAG" ]] || { echo "usage: $0 <tag> | --no-upload" >&2; exit 2; }
    command -v gh > /dev/null || { echo "error: gh not found" >&2; exit 1; }
    if [[ "$TAG" != "v$VERSION" ]]; then
        echo "error: tag $TAG, but Cargo.toml is version $VERSION (expected v$VERSION)" >&2
        exit 1
    fi
    TAG_COMMIT="$(git rev-parse --verify --quiet "refs/tags/$TAG^{commit}")" \
        || { echo "error: no tag $TAG here" >&2; exit 1; }
    if [[ "$(git rev-parse HEAD)" != "$TAG_COMMIT" ]]; then
        echo "error: HEAD is not $TAG; check the tag out first" >&2
        exit 1
    fi
    if [[ -n "$(git status --porcelain --untracked-files=no)" ]]; then
        echo "error: uncommitted changes; the build would not match $TAG" >&2
        exit 1
    fi
fi

# One kernel directory per CUDA image and GPU generation: the object files
# are named after their source alone.
OBJECTS="cuda-objects/$(tr -c 'A-Za-z0-9._\n-' '_' <<< "$CUDA_IMAGE")-sm$CAP"
mkdir -p "$CACHE"/{cargo,rustup,cudaforge,target,home} "$CACHE/$OBJECTS" dist

BUILDER="translate-cuda-builder:$(tr -c 'A-Za-z0-9._\n-' '_' <<< "${CUDA_IMAGE##*:}")"
echo "==> build image $BUILDER (from $CUDA_IMAGE)"
"$DOCKER" build --quiet --tag "$BUILDER" --build-arg "CUDA_IMAGE=$CUDA_IMAGE" \
    --file packaging/cuda-builder.Dockerfile packaging > /dev/null

echo "==> $VARIANT build in the container (cache: $CACHE)"
"$DOCKER" run --rm --init \
    --user "$(id -u):$(id -g)" \
    --volume "$PWD":/src --workdir /src \
    --volume "$CACHE":/cache \
    --env HOME=/cache/home \
    --env CARGO_HOME=/cache/cargo \
    --env RUSTUP_HOME=/cache/rustup \
    --env CUDAFORGE_HOME=/cache/cudaforge \
    --env CARGO_TARGET_DIR=/cache/target \
    --env MISTRALRS_CUDA_BUILD_ROOT="/cache/$OBJECTS" \
    --env CUDA_COMPUTE_CAP="$CAP" \
    --env CUDAFORGE_THREADS="$THREADS" \
    --env CARGO_INCREMENTAL=0 \
    --env CARGO_TERM_COLOR=always \
    --env VARIANT="$VARIANT" --env NAME="$NAME" \
    "$BUILDER" bash -euo pipefail -c '
        export PATH="/cache/cargo/bin:$PATH"
        if ! command -v rustup > /dev/null; then
            # HOME is the cache, not this uid'"'"'s passwd entry; that is intended.
            curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs \
                | RUSTUP_INIT_SKIP_SUDO_CHECK=yes sh -s -- -y --no-modify-path \
                    --profile minimal --default-toolchain stable
        else
            rustup toolchain install stable --profile minimal --no-self-update
        fi
        rustc --version
        nvcc --version | tail -1
        packaging/dist.sh "$VARIANT"
        # Runs here, so it runs on this glibc with nothing but the CUDA
        # runtime. The binary links the driver library (libcuda.so.1), which
        # only a machine with the NVIDIA driver has; the toolkit'"'"'s stub
        # stands in for it, which is enough to load and print the version.
        stub="$(mktemp -d)"
        ln -s /usr/local/cuda/lib64/stubs/libcuda.so "$stub/libcuda.so.1"
        ran="$(LD_LIBRARY_PATH="$stub" "dist/$NAME/translate" version)"
        rm -rf "$stub"
        echo "==> smoke test: $ran"
    '

TARBALL="dist/$NAME.tar.gz"
[[ -f "$TARBALL" && -f "$TARBALL.sha256" ]] || { echo "error: $TARBALL was not built" >&2; exit 1; }

if [[ $UPLOAD -eq 0 ]]; then
    echo "==> built $TARBALL (not uploaded)"
    exit 0
fi

# The draft is created by the GitHub workflow once the tag is pushed and the
# CPU build is through. Creating it here too would leave two drafts.
if ! DRAFT="$(gh release view "$TAG" --json isDraft --jq .isDraft 2> /dev/null)"; then
    cat >&2 << EOF
==> built $TARBALL, but there is no release for $TAG on GitHub yet.
    Push the tag and wait for the Release workflow to create the draft
    (gh run watch), then run this again: it will only upload.
EOF
    exit 3
fi
if [[ "$DRAFT" == true ]]; then
    gh release upload "$TAG" "$TARBALL" "$TARBALL.sha256" --clobber
else
    # Already published: add, but never replace a file people may have.
    gh release upload "$TAG" "$TARBALL" "$TARBALL.sha256"
fi
echo "==> uploaded $NAME.tar.gz to release $TAG"
