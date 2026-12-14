param([switch]$FinishExistingBatch)
$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..\..')).Path
Set-Location -LiteralPath $repoRoot
$qwenPython = Join-Path $repoRoot 'tools\qwen3-local\.venv\Scripts\python.exe'
$cosyPython = Join-Path $repoRoot 'tools\CosyVoice\.venv\Scripts\python.exe'
$reviewPython = Join-Path $repoRoot 'tools\kws-training\.venv\Scripts\python.exe'
$batchDir = Join-Path $repoRoot '音频\本地功能\合成声音\六功能_20261211'
function Invoke-Phase([string]$Python, [string[]]$Arguments) {
    Write-Host "Running $($Arguments -join ' ')"
    & $Python @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Phase failed: $($Arguments -join ' ') (exit $LASTEXITCODE)" }
}
$activePointer = Join-Path $PSScriptRoot 'active-dataset.json'
if (Test-Path -LiteralPath $activePointer) {
    $revision = (Get-Content -LiteralPath $activePointer -Raw | ConvertFrom-Json).revision
    $prepareScript = if ($revision -eq 'positive-snr-designed-primary-v3') { 'tools/local-commands/prepare_positive_training.py' } else { 'tools/local-commands/curate_policy.py' }
    Invoke-Phase $qwenPython @($prepareScript)
    $batchDir = (Get-Content -LiteralPath $activePointer -Raw | ConvertFrom-Json).root
    Invoke-Phase $qwenPython @('tools/local-commands/test_sampling.py')
    Invoke-Phase $qwenPython @('tools/local-commands/train.py')
    Invoke-Phase $qwenPython @('tools/local-commands/predict.py', (Join-Path $repoRoot '音频\本地功能\人声\本地语音3'), '--output', (Join-Path $batchDir 'model\原始MP3分类.json'))
    Invoke-Phase $qwenPython @('tools/local-commands/predict.py', (Join-Path $repoRoot '音频\本地功能\人声'), '--output', (Join-Path $batchDir 'model\真人36条分类.json'))
    Invoke-Phase $qwenPython @('tools/local-commands/report.py')
    return
}
if (-not $FinishExistingBatch) {
    Invoke-Phase $cosyPython @('tools/local-commands/prepare.py')
    Invoke-Phase $qwenPython @('tools/local-commands/synthesize.py', 'design')
    Invoke-Phase $cosyPython @('tools/local-commands/synthesize.py', 'clone')
}
foreach ($family in @('originals', 'design', 'clone')) {
    Invoke-Phase $reviewPython @('tools/local-commands/verify.py', $family)
}
Invoke-Phase $qwenPython @('tools/local-commands/review_index.py')
Invoke-Phase $qwenPython @('tools/local-commands/test_pipeline.py')
Invoke-Phase $qwenPython @('tools/local-commands/augment.py')
Invoke-Phase $qwenPython @('tools/local-commands/qa.py')
Invoke-Phase $qwenPython @('tools/local-commands/train.py')
Invoke-Phase $qwenPython @('tools/local-commands/predict.py', (Join-Path $repoRoot '音频\本地功能\人声\本地语音3'), '--output', (Join-Path $batchDir 'model\原始MP3分类.json'))
Invoke-Phase $qwenPython @('tools/local-commands/predict.py', (Join-Path $repoRoot '音频\本地功能\人声'), '--output', (Join-Path $batchDir 'model\真人36条分类.json'))
Invoke-Phase $qwenPython @('tools/local-commands/report.py')
