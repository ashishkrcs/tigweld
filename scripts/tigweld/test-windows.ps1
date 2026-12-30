# Checks the build on this PC: the CPU part, the memory tricks and the kernels of the card. No model is needed
#   .\test-windows.ps1
param([string] $Bin = "$PSScriptRoot\..\..\build\bin")
$log = Join-Path $Bin 'test-windows.log'
Get-ChildItem Env: | Where-Object { $_.Name -like 'TIGWELD_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }
Set-Content $log ''

function Test-One([string] $name, [string[]] $list, [hashtable] $switches = @{}) {
    foreach ($k in $switches.Keys) { Set-Item "Env:$k" $switches[$k] }
    $out = & (Join-Path $Bin $list[0]) @($list | Select-Object -Skip 1) 2>&1 | ForEach-Object { "$_" }
    $code = $LASTEXITCODE
    foreach ($k in $switches.Keys) { Remove-Item "Env:$k" }
    Add-Content $log (@("=== $name, exit code $code") + $out)
    $state = if ($code -ne 0) { 'FAILED' } elseif ($out -match 'skipped:') { 'SKIPPED' } else { 'ok' }
    Write-Host ('{0,-8} {1}' -f $state, $name)
}

$few = @{ TIGWELD_ANY_CARD = '1'; TIGWELD_FEW_COLS = '8' }
Test-One 'CPU part of the split'             @('test-cpu-ffn.exe')
Test-One 'weights over PCIe'                 @('test-cuda-weight-ring.exe')
Test-One 'shared pages of card memory'       @('test-cuda-pages.exe')
Test-One 'matmuls, usual kernels'            @('test-backend-ops.exe', 'test', '-b', 'CUDA0', '-o', 'MUL_MAT')
Test-One 'matmuls, -Kernels wide'            @('test-backend-ops.exe', 'test', '-b', 'CUDA0', '-o', 'MUL_MAT') ($few + @{ TIGWELD_MMVQ_WIDE = '1' })
Test-One 'matmuls, -Kernels few'             @('test-backend-ops.exe', 'test', '-b', 'CUDA0', '-o', 'MUL_MAT') ($few + @{ TIGWELD_MMVQ_WIDE = '1'; TIGWELD_MMVQ_FEW = '1'; TIGWELD_MMVF_FEW = '1' })
Test-One 'weights in tiles, -Kernels tiles'  @('test-cuda-tiles.exe') $few
Write-Host "details: $log"
