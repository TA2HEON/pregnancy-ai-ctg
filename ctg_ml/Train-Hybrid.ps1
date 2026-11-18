param(
    [ValidateSet('all','signal','image','hybrid')]
    [string]$Mode = 'all',
    [ValidateRange(1,1000)]
    [int]$Epochs = 40
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '..\.venv-ctg\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) { throw 'Project Python environment is missing. See README.md.' }
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$suffix = (Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '_' + [guid]::NewGuid().ToString('N').Substring(0,6)
$out = Join-Path $PSScriptRoot ('runs\hybrid_' + $suffix)
& $pythonExe (Join-Path $PSScriptRoot 'train_hybrid.py') train --config (Join-Path $PSScriptRoot 'config.json') --output $out --mode $Mode --epochs $Epochs
if ($LASTEXITCODE -ne 0) { throw 'Training failed. Read the error above.' }
Write-Output ('Report: ' + (Join-Path $out 'REPORT.md'))
