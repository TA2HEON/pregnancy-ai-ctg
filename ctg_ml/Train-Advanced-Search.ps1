$ErrorActionPreference='Stop'
$pythonExe=Join-Path $PSScriptRoot '..\.venv-ctg\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Project Python environment is missing.' }
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
& $pythonExe (Join-Path $PSScriptRoot 'monitor_search_local.py')
if ($LASTEXITCODE -ne 0) { throw 'See the error above.' }
