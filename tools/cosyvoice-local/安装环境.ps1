param([switch]$Repair)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $taskRoot)
$codeRoot = Join-Path $workspaceRoot 'tools\CosyVoice'
$taskTemp = Join-Path $taskRoot 'runtime\temp'
New-Item -ItemType Directory -Path $taskTemp -Force | Out-Null
$env:TEMP = $taskTemp
$env:TMP = $taskTemp
$env:UV_CACHE_DIR = Join-Path $codeRoot '.uv-cache'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $taskRoot 'runtime\python'
$env:UV_CONCURRENT_DOWNLOADS = '2'
$env:UV_CONCURRENT_BUILDS = '1'
$env:UV_CONCURRENT_INSTALLS = '1'
$env:PYTHONUTF8 = '1'
$basePython = Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.10.20-windows-x86_64-none\python.exe'
if (-not (Test-Path -LiteralPath $basePython)) {
    & uv python install 3.10.20 --no-bin
    if ($LASTEXITCODE -ne 0) { throw '项目内 Python 安装失败' }
}
$pythonPath = Join-Path $codeRoot '.venv\Scripts\python.exe'
& uv venv --allow-existing --relocatable --python $basePython (Join-Path $codeRoot '.venv')
if ($LASTEXITCODE -ne 0) { throw 'Python 环境创建失败' }
$requirementsFile = Join-Path $taskRoot 'requirements-windows.txt'
if (Test-Path -LiteralPath (Join-Path $taskRoot 'requirements-lock.txt')) {
    $requirementsFile = Join-Path $taskRoot 'requirements-lock.txt'
}
$installArgs = @('pip', 'install', '--python', $pythonPath, '--extra-index-url', 'https://download.pytorch.org/whl/cu121', '--index-strategy', 'unsafe-best-match', '--link-mode', 'hardlink', '--build-constraint', (Join-Path $taskRoot 'build-constraints.txt'), '-r', $requirementsFile)
if ($Repair) { $installArgs += '--reinstall' }
& uv @installArgs
if ($LASTEXITCODE -ne 0) { throw '依赖安装失败' }
& $pythonPath -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CUDA unavailable')"
