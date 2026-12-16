# Build a Windows release zip on a Windows machine:
#   dist\translate-<version>-<variant>-x86_64-windows.zip
#
#   pwsh packaging\dist-windows.ps1 cpu     no GPU needed
#   pwsh packaging\dist-windows.ps1 cuda    NVIDIA
#
# Windows PowerShell 5.1 runs it too. The release workflow is set up to run
# both variants on GitHub Windows runners. Neither has run there yet.
#
# Needs Rust (MSVC toolchain) and the Visual Studio C++ build tools. The
# cuda variant also needs git and the CUDA toolkit, with nvcc on PATH and
# CUDA_PATH set. It needs NVIDIA's cuDNN 9 archive for that toolkit too,
# unpacked, with CUDNN_PATH set to its folder. The zip gets NVIDIA's
# runtime DLLs from those two, so a PC that runs it needs only the driver.
# A driver refuses kernels from a toolkit newer than itself, so use a
# toolkit no newer than the oldest driver the zip should run on. Like
# dist.sh, the CPU baseline is x86-64-v3 (AVX2), and it builds in its own
# target directory.
# packaging/dist-windows.sh is the CPU build from Linux.

param([Parameter(Mandatory)][ValidateSet('cpu', 'cuda')][string]$Variant)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path -Parent $PSScriptRoot)

$env:RUSTFLAGS = "$env:RUSTFLAGS -C target-cpu=x86-64-v3".Trim()
# aws-lc-sys (TLS, pulled in by mistral.rs) assembles with NASM. Without
# it, use the objects the crate ships.
if (-not (Get-Command nasm -ErrorAction SilentlyContinue)) {
    $env:AWS_LC_SYS_PREBUILT_NASM = '1'
}
if ($Variant -eq 'cuda') {
    $features = @('--features', 'cuda')
    # Turing (RTX 20xx), as in dist.sh. Newer GPUs run these kernels.
    if (-not $env:CUDA_COMPUTE_CAP) { $env:CUDA_COMPUTE_CAP = '75' }
    # nvcc runs cl.exe and finds it only on PATH. Cargo finds MSVC by
    # itself, so outside a developer prompt cl is missing. Take the
    # environment of a Visual Studio developer prompt.
    if (-not (Get-Command cl -ErrorAction SilentlyContinue)) {
        $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
        $vs = if (Test-Path $vswhere) { & $vswhere -latest -products * -property installationPath }
        $devShell = if ($vs) { Join-Path $vs 'Common7\Tools\Microsoft.VisualStudio.DevShell.dll' }
        if (-not $devShell -or -not (Test-Path $devShell)) { throw "cl.exe not found. Run this from a Visual Studio developer prompt." }
        Import-Module $devShell
        Enter-VsDevShell -VsInstallPath $vs -SkipAutomaticLocation -DevCmdArguments '-arch=x64 -host_arch=x64' | Out-Null
    }
    # The CUDA 13 headers refuse cl's old preprocessor. mistral.rs passes
    # the switch for its own kernels. candle's build doesn't. /MD is for
    # candle's kernel libraries. See CUDA_NVCC_FLAGS below.
    $env:NVCC_PREPEND_FLAGS = "$env:NVCC_PREPEND_FLAGS -Xcompiler=/Zc:preprocessor -Xcompiler=/MD".Trim()
    # cl defaults to the static C runtime (/MT). Rust and ONNX Runtime use
    # the DLL one, and the link fails on the mix. mistral.rs passes this
    # variable on to cl for its kernels.
    if (-not $env:CUDA_NVCC_FLAGS) { $env:CUDA_NVCC_FLAGS = '/MD' }
    # NVIDIA's runtime DLLs for the zip. Look for them now, because the
    # build takes an hour. The exe doesn't start without cublas, cublasLt,
    # curand and nvrtc. OCR on the GPU needs cufft and cuDNN.
    function Find-NvidiaDlls([string]$root, [string]$var, [string]$hint, [string[]]$patterns) {
        if (-not $root) { throw "$var is not set. $hint" }
        if (-not (Test-Path -LiteralPath $root)) { throw "$var is $root, and that folder doesn't exist. $hint" }
        $dir = @((Join-Path $root 'bin\x64'), (Join-Path $root 'bin'), $root) |
            Where-Object { Test-Path (Join-Path $_ $patterns[0]) } | Select-Object -First 1
        foreach ($pattern in $patterns) {
            # nvrtc also comes as a second build, named .alt.dll.
            $found = @(if ($dir) {
                Get-ChildItem (Join-Path $dir $pattern) -File | Where-Object { $_.Name -notlike '*.alt.dll' }
            })
            if ($found.Count -eq 0) { throw "$pattern not found under $root ($var). $hint" }
            $found
        }
    }
    $nvidiaDlls = @(Find-NvidiaDlls $env:CUDA_PATH 'CUDA_PATH' 'Set CUDA_PATH to the CUDA toolkit folder. The toolkit needs cuBLAS, cuRAND, NVRTC and cuFFT installed.' @(
            'cublas64_*.dll', 'cublasLt64_*.dll', 'curand64_*.dll', 'nvrtc64_*.dll', 'cufft64_*.dll'))
    $nvidiaDlls += @(Find-NvidiaDlls $env:CUDNN_PATH 'CUDNN_PATH' "Unpack NVIDIA's cuDNN 9 archive for this CUDA version and set CUDNN_PATH to that folder." @(
            'cudnn*64_*.dll'))
} else {
    $features = @('--no-default-features')
}

$version = (Select-String -Path Cargo.toml -Pattern '^version = "(.*)"' | Select-Object -First 1).Matches.Groups[1].Value
$name = "translate-$version-$Variant-x86_64-windows"
$targetDir = if ($env:CARGO_TARGET_DIR) { $env:CARGO_TARGET_DIR } else { 'target' }
$targetDir = Join-Path $targetDir "dist-windows-$Variant"
$stage = Join-Path dist $name
$messages = New-TemporaryFile

if ($Variant -eq 'cuda') {
    # mistral.rs v0.9.4 doesn't compile with CUDA on Windows, and one of its
    # kernel calls passes 64-bit arguments as 32-bit there (upstream issue
    # 2575). Cargo can't patch a git dependency from a file, so patch
    # cargo's checkout of it. The patch changes nothing on Linux.
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
        throw "git not found. The cuda build patches mistral.rs with it, and mistral.rs's build clones CUTLASS with it."
    }
    $patch = Join-Path $PSScriptRoot 'patches\mistralrs-v0.9.4-windows-cuda.patch'
    cargo fetch --locked --target x86_64-pc-windows-msvc
    if ($LASTEXITCODE -ne 0) { throw "cargo fetch failed" }
    $rev = (Select-String -Path Cargo.lock -Pattern 'git\+https://github\.com/EricLBuehler/mistral\.rs\?[^#]*#([0-9a-f]{7})' |
        Select-Object -First 1).Matches.Groups[1].Value
    $cargoHome = if ($env:CARGO_HOME) { $env:CARGO_HOME } else { Join-Path $env:USERPROFILE '.cargo' }
    $mrs = Get-ChildItem (Join-Path $cargoHome 'git\checkouts') -Directory -Filter 'mistral.rs-*' |
        ForEach-Object { Join-Path $_.FullName $rev } | Where-Object { Test-Path $_ } | Select-Object -First 1
    if (-not $mrs) { throw "mistral.rs checkout $rev not found under $cargoHome" }
    # git writes to stderr when a check fails. Windows PowerShell turns
    # that into an error under 'Stop'.
    function Test-Patch([string[]]$how) {
        $eap = $ErrorActionPreference
        $ErrorActionPreference = 'Continue'
        git -C $mrs apply --check --ignore-whitespace @how $patch 2>&1 | Out-Null
        $ErrorActionPreference = $eap
        $LASTEXITCODE -eq 0
    }
    if (Test-Patch @()) {
        Write-Host "==> patching mistral.rs in $mrs"
        git -C $mrs apply --ignore-whitespace $patch
        if ($LASTEXITCODE -ne 0) { throw "git apply failed" }
        # Cargo doesn't notice edits to a git checkout.
        cargo clean --release --locked --target-dir $targetDir -p mistralrs-core -p mistralrs-quant
    } elseif (-not (Test-Patch @('--reverse'))) {
        throw "$patch doesn't fit the mistral.rs checkout in $mrs. Was mistral.rs upgraded?"
    }
}

Write-Host "==> cargo build --release --locked $features  (-> $targetDir)"
cargo build --release --locked --target-dir $targetDir --message-format=json-render-diagnostics @features > $messages
if ($LASTEXITCODE -ne 0) { throw "cargo build failed" }

if (Test-Path $stage) { Remove-Item -Recurse -Force $stage }
New-Item -ItemType Directory -Force $stage | Out-Null
Copy-Item (Join-Path $targetDir 'release\translate.exe') $stage

if ($Variant -eq 'cuda') {
    # ONNX Runtime's CUDA provider is two DLLs. It loads them from the exe's
    # folder.
    # ort-sys's build script message names where they are.
    $ortDir = Get-Content $messages | Select-String -SimpleMatch '#ort-sys@' |
        ForEach-Object { $_.Line | ConvertFrom-Json } |
        Where-Object { $_.reason -eq 'build-script-executed' } |
        ForEach-Object { $_.linked_paths } | Where-Object { $_ -like 'native=*' } |
        Select-Object -First 1
    $ortDir = "$ortDir" -replace '^native=', ''
    foreach ($dll in 'onnxruntime_providers_shared.dll', 'onnxruntime_providers_cuda.dll') {
        $path = Join-Path $ortDir $dll
        if (-not $ortDir -or -not (Test-Path $path)) { throw "$dll not found (ort-sys dir: $ortDir)" }
        Copy-Item $path $stage
    }
    # Windows looks in the exe's folder first, so these are the ones used
    # on a PC that has a toolkit too.
    $nvidiaDlls | Copy-Item -Destination $stage
    $notice = @(
        "NVIDIA made these DLLs. translate's MIT license doesn't cover them."
        ''
        ($nvidiaDlls | ForEach-Object { "  $($_.Name)" })
        ''
        'The cudnn files are under the cuDNN license:'
        '  https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html'
        'The others are under the CUDA Toolkit license:'
        '  https://docs.nvidia.com/cuda/eula/index.html'
        ''
        "They're here for translate.exe to use on a PC with an NVIDIA GPU."
        "Don't pass them on without translate.exe."
    )
    [IO.File]::WriteAllText((Join-Path (Resolve-Path $stage) 'NVIDIA-DLLS.txt'), ($notice -join "`r`n") + "`r`n")
}
Remove-Item $messages

# The C++ runtime DLLs. ONNX Runtime is built against them, so they cannot
# be linked in, and a clean Windows has none.
$redist = $env:VCToolsRedistDir
if (-not $redist) {
    $vswhere = Join-Path ${env:ProgramFiles(x86)} 'Microsoft Visual Studio\Installer\vswhere.exe'
    $vs = if (Test-Path $vswhere) { & $vswhere -latest -products * -property installationPath }
    $verFile = if ($vs) { Join-Path $vs 'VC\Auxiliary\Build\Microsoft.VCRedistVersion.default.txt' }
    if ($verFile -and (Test-Path $verFile)) {
        $redist = Join-Path $vs "VC\Redist\MSVC\$((Get-Content $verFile -TotalCount 1).Trim())"
    }
}
$crt = if ($redist) {
    Get-ChildItem (Join-Path $redist 'x64') -Directory -Filter 'Microsoft.VC14*.CRT' -ErrorAction SilentlyContinue |
        Sort-Object Name -Descending | Select-Object -First 1
}
foreach ($dll in 'vcruntime140.dll', 'vcruntime140_1.dll', 'msvcp140.dll', 'msvcp140_1.dll') {
    $path = if ($crt) { Join-Path $crt.FullName $dll }
    if (-not $path -or -not (Test-Path $path)) {
        throw "$dll not found. Install the Visual Studio C++ build tools, or set VCToolsRedistDir to their Redist\MSVC\<version> folder."
    }
    Copy-Item $path $stage
}

Copy-Item README.md, LICENSE $stage
Copy-Item -Recurse docs (Join-Path $stage 'docs') # the README links to these

$zip = Join-Path dist "$name.zip"
if (Test-Path $zip) { Remove-Item $zip }
# Windows' own tar. Compress-Archive in Windows PowerShell 5.1 writes the
# names with backslashes, and unzip on Linux then makes no folders.
& (Join-Path $env:SystemRoot 'System32\tar.exe') -a -c -f $zip -C dist $name
if ($LASTEXITCODE -ne 0) { throw "tar failed" }
$hash = (Get-FileHash -Algorithm SHA256 $zip).Hash.ToLower()
# The same line sha256sum writes, so `sha256sum -c` works on it.
[IO.File]::WriteAllText((Join-Path (Resolve-Path dist) "$name.zip.sha256"), "$hash  $name.zip`n")
Write-Host "==> $zip ($([math]::Round((Get-Item $zip).Length / 1MB)) MB)"
