$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $taskRoot)
$taskTemp = Join-Path $taskRoot 'runtime\temp'
New-Item -ItemType Directory -Path $taskTemp -Force | Out-Null
$env:TEMP = $taskTemp
$env:TMP = $taskTemp
$env:UV_CACHE_DIR = Join-Path $workspaceRoot 'tools\CosyVoice\.uv-cache'
$env:UV_CONCURRENT_DOWNLOADS = '2'
$env:UV_CONCURRENT_BUILDS = '1'
$env:UV_CONCURRENT_INSTALLS = '1'
$env:PYTHONUTF8 = '1'
$basePython = Join-Path $workspaceRoot 'tools\cosyvoice-local\runtime\python\cpython-3.10.20-windows-x86_64-none\python.exe'
$pythonPath = Join-Path $taskRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonPath)) {
    & uv venv --relocatable --python $basePython (Join-Path $taskRoot '.venv')
    if ($LASTEXITCODE -ne 0) { throw 'Python 环境创建失败' }
}
$requirementsPath = Join-Path $taskRoot 'requirements.txt'
if (Test-Path -LiteralPath (Join-Path $taskRoot 'requirements-lock.txt')) {
    $requirementsPath = Join-Path $taskRoot 'requirements-lock.txt'
}
& uv pip install --python $pythonPath --extra-index-url https://download.pytorch.org/whl/cu124 --index-strategy unsafe-best-match --link-mode hardlink -r $requirementsPath
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败' }
& $pythonPath -c "import torch; print(torch.__version__); print('CUDA:', torch.cuda.is_available())"
