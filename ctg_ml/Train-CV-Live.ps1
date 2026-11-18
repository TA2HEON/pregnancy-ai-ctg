param([ValidateRange(1,1000)][int]$Epochs = 40,[switch]$ViewOnly)
$ErrorActionPreference='Stop'
$pythonExe=Join-Path $PSScriptRoot '..\.venv-ctg\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Project Python environment is missing.' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
if ($ViewOnly) { & $pythonExe (Join-Path $PSScriptRoot 'monitor_local.py') }
else { & $pythonExe (Join-Path $PSScriptRoot 'monitor_local.py') --train --epochs $Epochs }
if ($LASTEXITCODE -ne 0) { throw 'See the error above.' }
