# Building from source

You need stable Rust (`cargo` 1.85 or newer) and, for a GPU build, the
NVIDIA driver and the CUDA toolkit with `nvcc` on your PATH.

`./install.sh` builds and installs. Pick the command for your GPU.

| Your GPU | Command |
|---|---|
| RTX 30xx / 40xx / 50xx, A100, H100 | `./install.sh` |
| older NVIDIA (Pascal, Turing) | `./install.sh --features cuda` |
| none | `./install.sh --no-default-features` |

Before the first CUDA build:

- It compiles a few hundred GPU kernels and takes about 70 minutes.
  Later builds reuse them.
- `install.sh` sets `CUDAFORGE_THREADS=3`. Each parallel `nvcc` run takes
  about 3 GB of RAM, and the limit keeps a 32 GB machine out of swap.
- If your GCC is newer than CUDA supports, point `nvcc` at an older one
  with `NVCC_CCBIN`, for example `/usr/bin/g++-15`.
- mistral.rs 0.9.4 comes from git, because crates.io stops at 0.8.1.
  candle comes from the same git revision. The Whisper speech model uses
  candle too.

On a 4090 with shisa-v2.1-qwen3-8B Q4_K_M, a dialogue line translates in
110 to 190 ms and three lines in about 250 ms.

## CUDA + FlashAttention 2 (default, fastest)

```sh
# 1. Install the CUDA toolkit so nvcc is available.
#    Arch:   sudo pacman -S cuda
#    Ubuntu: sudo apt install nvidia-cuda-toolkit
#    Fedora: sudo dnf install cuda-toolkit
#
# 2. Make sure nvcc is on PATH:
which nvcc || export PATH=/opt/cuda/bin:$PATH

# 3. Build + install. Default is `--features flash-attn`, which pulls
#    in CUDA + FlashAttention 2 and sets RUSTFLAGS=-C target-cpu=native.
./install.sh
```

That installs the binary at `~/.cargo/bin/translate`. It also adds two
desktop entries in `~/.local/share/applications`. "Translate" has Select,
Auto-detect, Show-hide, Settings and Quit actions. "Translate Settings"
opens the settings window. Add `~/.cargo/bin` to your `PATH` if it isn't
there.

FA2 works on Ampere and newer cards (RTX 30xx, 40xx, 50xx, A100, H100).
On older cards use plain CUDA, below.

## CUDA only, for Pascal and Turing GPUs

```sh
./install.sh --features cuda
```

## Don't build with cuDNN

mistral.rs 0.8 has a device-mismatch bug in GGUF inference when cuDNN is
enabled. Don't use `--features cudnn` until that's fixed upstream. This
is only about the mistral.rs feature. cuDNN for OCR is fine.

## CPU-only

```sh
./install.sh --no-default-features
```

7B and 8B models run on a recent x86 CPU with AVX-512, about 10 to 20
times slower than on a GPU.

## CUDA graphs

mistral.rs CUDA graphs are disabled by default (`MISTRALRS_CUDA_GRAPHS=0`).
Graph capture conflicts with ONNX Runtime's OCR on the same GPU and
crashes the daemon. Decoding is 15 to 25% slower without them.

## Releasing

A release has a CPU tarball and a CUDA tarball. They're built in
different places.

1. Set the version in `Cargo.toml`, commit, and push a `v<version>` tag.
   The Release workflow on GitHub builds the CPU tarball and creates a
   draft release with it.
2. With that tag checked out, run `packaging/release-cuda.sh v<version>`.
   It builds the CUDA tarball in a Docker container and adds it to the
   draft. The host doesn't need the CUDA toolkit.
3. Check the draft and publish it.

The CUDA tarball is built locally because its GPU kernels need more
memory and time than GitHub's hosted runners have. The container is the
same Ubuntu 24.04 the CPU tarball is built on, so both need the same
glibc.

The first build takes about 80 minutes. The compiled kernels are kept in
`~/.cache/translate-release` and reused until mistral.rs, the CUDA image
or the targeted GPU generation changes. Later builds take 13 minutes at
most.

`packaging/release-cuda.sh --no-upload` builds the working tree without
touching GitHub.
