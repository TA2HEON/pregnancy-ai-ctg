param(
    [ValidateSet('Holdout', 'CrossValidation', 'FinalAll')]
    [string]$Mode = 'Holdout',
    [ValidateRange(1, 10000)]
    [int]$MaxRounds = 600
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '..\.venv-ctg\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Project Python environment is missing. See README.md.'
}
if ($Mode -ne 'Holdout' -and $PSBoundParameters.ContainsKey('MaxRounds')) {
    throw 'MaxRounds is supported only in Holdout mode; other modes preserve the validated configuration.'
}
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$configPath = Join-Path $PSScriptRoot 'config.json'
$suffix = (Get-Date -Format 'yyyyMMdd_HHmmss_fff') + '_' + [guid]::NewGuid().ToString('N').Substring(0,6)
$runFolder = Join-Path $PSScriptRoot ('runs\binary_' + $Mode.ToLower() + '_' + $suffix)
switch ($Mode) {
    'Holdout' {
        & $pythonExe (Join-Path $PSScriptRoot 'train_binary_local.py') --config $configPath --output $runFolder --max-rounds $MaxRounds
    }
    'CrossValidation' {
        & $pythonExe (Join-Path $PSScriptRoot 'evaluate_binary.py') --config $configPath --output $runFolder
    }
    'FinalAll' {
        Write-Output 'FinalAll trains all development records. It does NOT produce a new held-out accuracy.'
        & $pythonExe (Join-Path $PSScriptRoot 'binary_model.py') train --config $configPath --output $runFolder
    }
}
if ($LASTEXITCODE -ne 0) { throw 'Training failed. Read the error above.' }
Write-Output ('Results: ' + $runFolder)
Write-Output ('Report: ' + (Join-Path $runFolder 'REPORT.md'))
