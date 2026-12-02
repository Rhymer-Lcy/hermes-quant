# FWD-1 nightly scheduled-task wrapper (research only): runs fwd_nightly.py with the research tree
# first on sys.path, logs to data/forward/logs/nightly_<yyyyMMdd>.log, propagates the exit code.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = "D:\Anaconda3\envs\hermes\python.exe"
$logdir = Join-Path $repo "data\forward\logs"
New-Item -ItemType Directory -Force -Path $logdir | Out-Null
$log = Join-Path $logdir ("nightly_{0:yyyyMMdd}.log" -f (Get-Date))
$env:PYTHONPATH = Join-Path $repo "src"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:NO_PROXY = "*"
"=== start $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File -FilePath $log -Append -Encoding utf8
$ErrorActionPreference = "Continue"
& $py (Join-Path $repo "scripts\research\fwd_nightly.py") *>&1 | Out-File -FilePath $log -Append -Encoding utf8
$code = $LASTEXITCODE
"=== exit $code $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File -FilePath $log -Append -Encoding utf8
exit $code
