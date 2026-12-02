# FWD-1 scheduled-task wrapper (research only): runs fwd_capture.py with the research tree first on
# sys.path (the hermes package is installed editable from F:/hermes-quant), logs to
# data/forward/logs/capture_<yyyyMMdd>.log and propagates the exit code. Retries a failed capture
# (exit 1) up to 6 times, 10 minutes apart; exit 0 and 2 return at once.
$ErrorActionPreference = "Stop"
$repo = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$py = "D:\Anaconda3\envs\hermes\python.exe"
$logdir = Join-Path $repo "data\forward\logs"
New-Item -ItemType Directory -Force -Path $logdir | Out-Null
$log = Join-Path $logdir ("capture_{0:yyyyMMdd}.log" -f (Get-Date))
$env:PYTHONPATH = Join-Path $repo "src"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUNBUFFERED = "1"
$env:NO_PROXY = "*"
$code = 1
for ($i = 1; $i -le 6; $i++) {
  "=== attempt $i $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss') ===" | Out-File -FilePath $log -Append -Encoding utf8
  $ErrorActionPreference = "Continue"
  & $py (Join-Path $repo "scripts\research\fwd_capture.py") *>&1 | Out-File -FilePath $log -Append -Encoding utf8
  $code = $LASTEXITCODE
  $ErrorActionPreference = "Stop"
  "=== exit $code ===" | Out-File -FilePath $log -Append -Encoding utf8
  if ($code -ne 1) { break }
  Start-Sleep -Seconds 600
}
exit $code
