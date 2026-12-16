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

## Windows

The Windows build is new. I tested it in a Windows 11 virtual machine
and on a rented Windows Server 2025 machine with an NVIDIA T4. What
works is in [windows.md](windows.md).

### Cross build from Linux

This builds the CPU zip on Linux. You need
[cargo-xwin](https://github.com/rust-cross/cargo-xwin) (`cargo install
--locked cargo-xwin`), clang, lld, nasm and zip. The first build
downloads the Windows SDK and CRT into `~/.cache/cargo-xwin`.

```sh
packaging/dist-windows.sh
```

It writes `dist/translate-<version>-cpu-x86_64-windows.zip` and its
`.sha256`. The zip has `translate.exe`, the README, the license and
these docs.

The exe needs the Visual C++ runtime DLLs, and Linux has no copy of
them. To put them in the zip, copy `vcruntime140.dll`,
`vcruntime140_1.dll`, `msvcp140.dll` and `msvcp140_1.dll` out of a
Visual Studio install on Windows, from its `x64\Microsoft.VC143.CRT`
redistributable folder. Put them in one folder and pass it as
`VCRT_DIR`:

```sh
VCRT_DIR=/path/to/dlls packaging/dist-windows.sh
```

Without it, the zip needs the Visual C++ Redistributable on the machine
that runs it. The script says so at the end.

A plain `cargo xwin build --target x86_64-pc-windows-msvc
--no-default-features` fails at the link step. ONNX Runtime asks for
`DirectML.lib` and `PathCch.lib`. cargo-xwin's SDK has them in lower
case. `dist-windows.sh` makes links with the right names in
`target/dist-windows-cpu/libcase`. Put that folder in `LIB` for your own
builds:

```sh
LIB=$PWD/target/dist-windows-cpu/libcase cargo xwin build --target x86_64-pc-windows-msvc --no-default-features
```

`DirectML.dll` is loaded only when it's used. Wine doesn't have it, and
the exe still starts there.

### Native build on Windows

You need Rust with the MSVC toolchain and the Visual Studio Build Tools
with the C++ workload.

```powershell
cargo build --release --no-default-features
```

`packaging\dist-windows.ps1 cpu` makes the same zip as
`dist-windows.sh`. It also copies the four runtime DLLs into the zip,
from the Visual Studio redistributable folder. It finds that folder
through `VCToolsRedistDir`, or through `vswhere` when that isn't set, and
stops if the DLLs aren't there. It took 28 minutes on 8 cores. The
Release workflow runs it on a GitHub Windows runner, where the job took
30 minutes. If NASM isn't on your `PATH`, the script sets
`AWS_LC_SYS_PREBUILT_NASM=1`. Set it yourself for a plain `cargo build`.

### CUDA on Windows

Use `packaging\dist-windows.ps1 cuda`. A plain
`cargo build --features cuda` doesn't work on Windows. The script does
what that build is missing:

- It loads the Visual Studio developer environment, because `nvcc` needs
  `cl.exe` on the `PATH`.
- It sets the compiler flags the GPU kernels need with MSVC.
- It patches cargo's copy of mistral.rs with
  `packaging/patches/mistralrs-v0.9.4-windows-cuda.patch`. mistral.rs
  v0.9.4 doesn't compile with CUDA on Windows. Once it does, it crashes
  on the first translation (mistral.rs issue 2575).
- It copies ONNX Runtime's `onnxruntime_providers_shared.dll` and
  `onnxruntime_providers_cuda.dll` next to the exe.
- It copies NVIDIA's runtime DLLs from the CUDA toolkit and from cuDNN
  next to the exe, so a PC that runs the zip needs only the driver.

On top of what the CPU build needs, you need git, the CUDA toolkit and
NVIDIA's cuDNN 9 archive for that toolkit. `nvcc` has to be on your
`PATH`. The toolkit's installer sets `CUDA_PATH`. Unpack the cuDNN
archive and set `CUDNN_PATH` to its folder. Nothing is compiled against
cuDNN. The script copies its DLLs into the zip.

Build with a toolkit no newer than the oldest driver the zip should run
on. A driver refuses kernels built with a toolkit newer than itself. With CUDA 13.3
the build failed to load its kernels on a driver for CUDA 13.2
(`CUDA_ERROR_UNSUPPORTED_PTX_VERSION`). With CUDA 13.0 it worked.

A build from nothing took 62 minutes on 8 cores, and 70 minutes in the
Release workflow on GitHub. One kernel file takes about half an hour on
one core. Set `MISTRALRS_CUDA_BUILD_ROOT` to a folder to keep the
compiled kernels for the next build. Use a new folder when you change
the toolkit version.

What the zip needs at run time is in
[windows.md](windows.md#the-cuda-zip). FlashAttention hasn't been tried
on Windows.

## Releasing

A release has a CPU tarball and a CUDA tarball for Linux, and a CPU zip
and a CUDA zip for Windows. They're built in different places.

1. Run the Release workflow by hand on main, so the tag build can use
   its kernel cache. Then set the version in `Cargo.toml`, commit, and
   push a `v<version>` tag. The Release workflow on GitHub builds the CPU
   tarball and creates a draft release with it. It also has a job for
   each Windows zip. Both have run by hand, but not on a tag yet. A
   Windows job that fails doesn't stop the release. Its zip is left out.
2. With that tag checked out, run `packaging/release-cuda.sh v<version>`.
   It builds the CUDA tarball in a Docker container and adds it to the
   draft. The host doesn't need the CUDA toolkit.
3. Check the draft and publish it.

The Linux CUDA tarball is built locally because its FlashAttention
kernels need more memory and time than GitHub's hosted runners have. The
Windows CUDA zip is built without them. The container is the
same Ubuntu 24.04 the CPU tarball is built on, so both need the same
glibc.

The first run of `release-cuda.sh` takes about 80 minutes. The compiled
kernels are kept in
`~/.cache/translate-release` and reused until mistral.rs, the CUDA image
or the targeted GPU generation changes. Later builds take 13 minutes at
most.

`packaging/release-cuda.sh --no-upload` builds the working tree without
touching GitHub.
