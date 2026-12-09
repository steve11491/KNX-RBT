$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$workspaceRoot = Split-Path -Parent (Split-Path -Parent $taskRoot)
$pythonPath = Join-Path $workspaceRoot 'tools\CosyVoice\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$taskTemp = Join-Path $taskRoot 'runtime\temp'
New-Item -ItemType Directory -Path $taskTemp -Force | Out-Null
$env:TEMP = $taskTemp
$env:TMP = $taskTemp
Set-Location -LiteralPath $taskRoot
& $pythonPath -u (Join-Path $taskRoot 'app.py')
