# Builds llama-server for one card with Clang (CPU part), the compiler of Visual Studio 2022 (as host compiler of CUDA) and Ninja
#   .\build-windows.ps1 [-Arch 89] [-Jobs 4]
param([string] $Arch = '89', [int] $Jobs = 4)
$ErrorActionPreference = 'Stop'
$root = (Resolve-Path "$PSScriptRoot\..\..").Path

$vswhere = "${env:ProgramFiles(x86)}\Microsoft Visual Studio\Installer\vswhere.exe"
if (-not (Test-Path $vswhere)) { throw 'Visual Studio Build Tools 2022 are missing' }
$vs = & $vswhere -products * -version '[17.0,18.0)' -latest -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath
if (-not $vs) { throw 'the C++ tools of Visual Studio 2022 are missing' }
# the environment of the x64 developer prompt
cmd /c "`"$vs\VC\Auxiliary\Build\vcvars64.bat`" >nul && set" | ForEach-Object {
    if ($_ -match '^([^=]+)=(.*)$') { Set-Item "Env:$($Matches[1])" $Matches[2] }
}

$clang = @("$env:ProgramFiles\LLVM\bin\clang-cl.exe", "$vs\VC\Tools\Llvm\x64\bin\clang-cl.exe") | Where-Object { Test-Path $_ } | Select-Object -First 1
if (-not $clang) { throw 'clang-cl.exe is missing: winget install LLVM.LLVM' }
if (-not $env:CUDA_PATH) { throw 'CUDA_PATH is not set: the CUDA toolkit is missing, or this window is older than its installation' }
foreach ($t in 'cmake', 'ninja', 'cl') { if (-not (Get-Command $t -ErrorAction SilentlyContinue)) { throw "$t is missing" } }
Write-Host "Visual Studio: $vs`nClang: $clang`nCUDA: $env:CUDA_PATH"

$p = { param($x) $x -replace '\\', '/' }
cmake -S $root -B "$root\build" -G Ninja -DCMAKE_BUILD_TYPE=Release `
    "-DCMAKE_C_COMPILER=$(& $p $clang)" "-DCMAKE_CXX_COMPILER=$(& $p $clang)" `
    "-DCMAKE_CUDA_COMPILER=$(& $p "$env:CUDA_PATH\bin\nvcc.exe")" "-DCMAKE_CUDA_HOST_COMPILER=$(& $p (Get-Command cl).Source)" `
    -DGGML_CUDA=ON "-DCMAKE_CUDA_ARCHITECTURES=$Arch" -DGGML_NATIVE=OFF -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON `
    -DGGML_OPENMP=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TESTS=ON
if ($LASTEXITCODE -ne 0) { throw 'cmake failed' }
cmake --build "$root\build" -j $Jobs --target llama-server llama-bench test-backend-ops test-cpu-ffn test-cuda-tiles test-cuda-weight-ring test-cuda-pages -- -k 0
if ($LASTEXITCODE -ne 0) { throw 'the build failed' }
Write-Host "ready: $root\build\bin"
