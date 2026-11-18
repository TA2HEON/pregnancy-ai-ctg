$ErrorActionPreference='Stop'
$pythonExe=Join-Path $PSScriptRoot '..\.venv-ctg\Scripts\python.exe'
$experimentFolder=Join-Path $PSScriptRoot ('runs\tabiclv2_cpu_'+(Get-Date -Format 'yyyyMMdd_HHmmss')+'_'+([guid]::NewGuid().ToString('N').Substring(0,6)))
$env:PYTHONUTF8='1'
$env:PYTHONIOENCODING='utf-8'
& $pythonExe (Join-Path $PSScriptRoot 'evaluate_tabicl_local.py') --output $experimentFolder
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed. See the error above.' }
& $pythonExe (Join-Path $PSScriptRoot 'evaluate_tabicl_local.py') --output $experimentFolder --audit-only
if ($LASTEXITCODE -ne 0) { throw 'Prediction audit failed.' }
& $pythonExe (Join-Path $PSScriptRoot 'audit_tabicl_context.py') --run $experimentFolder
if ($LASTEXITCODE -ne 0) { throw 'Training context audit failed.' }
& $pythonExe (Join-Path $PSScriptRoot 'report_tabicl_local.py') --run $experimentFolder
if ($LASTEXITCODE -ne 0) { throw 'Report generation failed.' }
Write-Host ('Results: '+$experimentFolder)
Start-Process -FilePath (Join-Path $experimentFolder 'snapshot.html')
