# Muse Glimmer 1.5 30B on an RTX 4060 Laptop (8 GB) with 16 GB of RAM, on Windows
#
#   .\run-glimmer-4060.ps1                      text, with the fastest settings found on this laptop
#   .\run-glimmer-4060.ps1 -Vision              with images. The encoder stays on the SSD, the card gets it part by part
#   .\run-glimmer-4060.ps1 -Hermes              for an agent: more checkpoints, and saved chats in RAM. Also with -Vision
#   -ImageTokens  size of each image in tokens, up to 4096. Without it the model decides, up to 1024
#   -Kernels  none, wide, few or tiles: each level has the ones before it too
#   -CpuMiB   MiB of the feed-forward weights without a fixed place on the card. Less is faster, too little ends in "out of memory"
#   -Ctx      context, a multiple of 4096
#   -Threads  threads of the CPU part. -PCores fixes them to one thread per P-core (13th generation Core i9 HX: 8 of them)
#   -NoDraft  without the draft model
#   -Trace    prints the times of a step while it writes
#   -Curve    ms of a step with 1 to 8 tokens, for the length of the drafts
#   -CacheMiB most RAM for saved chats with -Hermes. The server keeps 1 GiB free for other programs
#   -Extra    more arguments for llama-server
param(
    [string]   $Models  = "$env:USERPROFILE\models\glimmer",
    [string]   $Bin     = "$PSScriptRoot\..\..\build\bin",
    [ValidateSet('none', 'wide', 'few', 'tiles')]
    [string]   $Kernels = 'tiles',
    [int]      $CpuMiB  = 1536,
    [int]      $Ctx     = 65536,
    [int]      $Threads = 8,
    [switch]   $PCores,
    [switch]   $NoDraft,
    [switch]   $Vision,
    [ValidateRange(0, 4096)]
    [int]      $ImageTokens = 0,
    [switch]   $Hermes,
    [ValidateRange(256, 8192)]
    [int]      $CacheMiB = 2048,
    [switch]   $Trace,
    [string]   $Curve   = '46.0,46.3,46.6,46.8,47.8,50.6,54.0,58.0',
    [int]      $Port    = 8080,
    [string[]] $Extra   = @()
)
$ErrorActionPreference = 'Stop'

$server = Join-Path $Bin 'llama-server.exe'
$model  = Join-Path $Models 'Muse-Glimmer-1.5-30B-GSQ-RCO-IQ2_XS.gguf'
$draft  = Join-Path $Models 'DFlash2-Muse-Glimmer-1.5-30B-LowVRAM-L3.gguf'
$words  = Join-Path $PSScriptRoot 'files\glimmer-words.i32'
$dirs   = Join-Path $PSScriptRoot 'files\glimmer-dirs.f32'
$mmproj = Join-Path $Models 'mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf'
$need   = @($server, $model, $words, $dirs)
if (-not $NoDraft) { $need += $draft }
if ($Vision) { $need += $mmproj }
foreach ($f in $need) {
    if (-not (Test-Path -LiteralPath $f)) { throw "missing file: $f" }
}
if ($Ctx % 4096 -ne 0) { throw 'Ctx has to be a multiple of 4096' }

# nothing stays from an earlier start in the same window
Get-ChildItem Env: | Where-Object { $_.Name -like 'TIGWELD_*' } | ForEach-Object { Remove-Item "Env:$($_.Name)" }

$s = [ordered]@{
    # the output matrix stays in RAM, the card has a rough copy
    TIGWELD_DRAFT_VOCAB = $words; TIGWELD_DRAFT_VOCAB_N = 12288; TIGWELD_DRAFT_VOCAB_SEEN = 4096
    TIGWELD_SPLIT_HEAD = $dirs; TIGWELD_SPLIT_HEAD_CUT = 10; TIGWELD_SPLIT_HEAD_MARGIN = 3
    # the split of the feed-forward weights. Not here: TIGWELD_FFN_LOAN_MIB and TIGWELD_THP need Linux, TIGWELD_FFN_AHEAD is made for a CPU with several L3 caches
    TIGWELD_FFN_CPU_MIB = $CpuMiB; TIGWELD_FFN_LEND = 1; TIGWELD_FFN_RING = 1; TIGWELD_FFN_POOL = 1; TIGWELD_FFN_TAIL_MIB = 108
    TIGWELD_FFN_ROWS = '3:3,4:50,5:26,6:6,7:4,8:11'; TIGWELD_FFN_ENDS = 1
    # Turing only and not here: TIGWELD_FATTN_Q4, TIGWELD_FATTN_LONG, TIGWELD_MASK_LENS
    TIGWELD_KV_PAD = 4096; TIGWELD_KV_SWA = 'q8_0'
    TIGWELD_CPU_FEW = 1; TIGWELD_FEW_COLS = 8; TIGWELD_Q8_SHARE = 1
    TIGWELD_LATE_SYNC = 2; TIGWELD_ROUTER_HOST = 1; TIGWELD_KERNEL_COPY = 262144; TIGWELD_COPY_MERGE = 1; TIGWELD_GRAPH_ARENAS = 16
    TIGWELD_CUDA_STACK = 416; TIGWELD_TOKEN_CACHE = 1; TIGWELD_FAST_TOP_K = 1; TIGWELD_DEVICE_TOP_K = 64; GGML_CUDA_DISABLE_GRAPHS = 1
}
if (-not $NoDraft) {
    $s.TIGWELD_FFN_INP_LAYERS = 5; $s.TIGWELD_DRAFT_FFN_CPU = 2560; $s.TIGWELD_SPEC_SHARE_TP = 1
    $s.TIGWELD_BLOCK_VERIFY = 1; $s.TIGWELD_SPEC_TRIM = 1; $s.TIGWELD_SPEC_LAZY_CLONE = 1
    $s.TIGWELD_SPEC_ADAPTIVE = 1; $s.TIGWELD_SPEC_ADAPTIVE_CURVE = $Curve; $s.TIGWELD_SPEC_ADAPTIVE_MARGIN = 1.2
}
$level = @('none', 'wide', 'few', 'tiles').IndexOf($Kernels)
if ($level -ge 1) { $s.TIGWELD_ANY_CARD = 1; $s.TIGWELD_MMVQ_WIDE = 1 }
if ($level -ge 2) { $s.TIGWELD_MMVQ_FEW = 1; $s.TIGWELD_MMVF_FEW = 1 }
if ($level -ge 3) { $s.TIGWELD_TILES = 2; $s.TIGWELD_FFN_TIMES = '200000,1.32,8000000' }
if ($Vision) { $s.TIGWELD_MMPROJ_HOST = 2 }
if ($Hermes) { $s.TIGWELD_CKPT_SYSTEM = 4096; $s.TIGWELD_SKIP_COMPACTED = 1; $s.TIGWELD_KEEP_SPLITS = 1; $s.TIGWELD_RAM_KEEP_MIB = 1024 }
if ($Trace) { $s.TIGWELD_SPEC_TRACE = 1 }
$s.TIGWELD_FFN_PLAN = Join-Path $Models 'glimmer-plan-4060.txt'
foreach ($k in $s.Keys) {
    Set-Item "Env:$k" ([string]::Format([Globalization.CultureInfo]::InvariantCulture, '{0}', $s[$k]))
}

$a = @('-m', $model, '--fit', 'off', '-ngl', '99', '-c', $Ctx, '-np', '1', '-fa', 'on', '-t', $Threads, '-ub', '512', '-b', '512',
    '-ctk', 'q4_0', '-ctv', 'q4_0', '-lm', 'mmap', '-ot', 'blk\.\d+\.ffn_(up|gate|down)\.weight=CPU,^output\.weight$=CPU')
if (-not $NoDraft) {
    $a += @('--spec-draft-model', $draft, '--spec-draft-ngl', '99', '--spec-type', 'draft-dflash2', '--spec-draft-n-max', '7',
        '--spec-draft-sampling', 'probabilistic', '--spec-draft-n-ubatch', '128', '-ctkd', 'q8_0', '-ctvd', 'q8_0',
        '-otd', '^selector_(predecessor|successor)\.weight$=CUDA0_Mapped,blk\.\d+\.ffn_(gate|up|down)\.weight=CPU')
}
if ($PCores) { $a += @('--cpu-mask', '0x5555', '--cpu-strict', '1'); $a[$a.IndexOf('-t') + 1] = 8 }
$a += @('--temp', '1.0', '--top-p', '0.95', '--top-k', '64', '--min-p', '0', '--jinja', '--reasoning-format', 'deepseek',
    '-cram', $(if ($Hermes) { $CacheMiB } else { 0 }), '--ctx-checkpoints', $(if ($Hermes) { 8 } else { 4 }), '--alias', 'muse-glimmer-1.5', '--host', '127.0.0.1', '--port', $Port)
if ($Vision) {
    $a += @('--mmproj', $mmproj)
    if ($ImageTokens -gt 0) { $a += @('--image-min-tokens', $ImageTokens, '--image-max-tokens', $ImageTokens) }
}

$free = [math]::Round((Get-CimInstance Win32_OperatingSystem).FreePhysicalMemory / 1MB, 1)
Write-Host "kernels: $Kernels, split: $CpuMiB MiB, context: $Ctx, images: $Vision, Hermes: $Hermes, free RAM: $free GiB"
if ($free -lt 6) { Write-Warning 'less than 6 GiB of RAM are free, close other programs if the start is slow or fails' }
& $server @a @Extra
