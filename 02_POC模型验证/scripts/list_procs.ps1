# List project-related python processes (benchmarks / downloader) to spot leftover children
# after a task was stopped. ASCII only: PowerShell 5 reads BOM-less UTF-8 scripts as ANSI.
# Usage: powershell.exe -NoProfile -ExecutionPolicy Bypass -File scripts/list_procs.ps1
$ps = Get-CimInstance Win32_Process -Filter "Name='python.exe'" |
    Where-Object { $_.CommandLine -match 'bench_|pget|test_smoke|kws_selfcheck' }
"matched processes: " + ($ps | Measure-Object).Count
foreach ($p in $ps) {
    $g = Get-Process -Id $p.ProcessId -ErrorAction SilentlyContinue
    $cmd = $p.CommandLine
    $i = $cmd.IndexOf('scripts')
    if ($i -lt 0) { $i = 0 }
    $len = [Math]::Min(120, $cmd.Length - $i)
    $short = $cmd.Substring($i, $len)
    $start = "?"
    $cpu = -1
    if ($g) { $start = $g.StartTime.ToString('HH:mm:ss'); $cpu = [math]::Round($g.CPU) }
    "{0,6} | parent={1,6} | start={2} | cpu={3,5}s | {4}" -f $p.ProcessId, $p.ParentProcessId, $start, $cpu, $short
}
