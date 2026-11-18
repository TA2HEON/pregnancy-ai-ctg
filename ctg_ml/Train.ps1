param(
    [ValidateSet('both', 'cnn', 'xgboost', 'patchtst')]
    [string]$Model = 'both',
    [ValidateRange(1, 1000)]
    [int]$Epochs = 60
)
$ErrorActionPreference = 'Stop'
$pythonExe = Join-Path $PSScriptRoot '..\.venv-ctg\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Project Python environment is missing. Follow README.md installation steps.'
}
$runScript = Join-Path $PSScriptRoot 'run.py'
$configPath = Join-Path $PSScriptRoot 'config.json'
$runFolder = Join-Path $PSScriptRoot ('runs\experiment_' + (Get-Date -Format 'yyyyMMdd_HHmmss'))
& $pythonExe $runScript --config $configPath --run-dir $runFolder train --model $Model --epochs $Epochs
if ($LASTEXITCODE -ne 0) { throw 'Training failed. See the error above.' }
if ($Model -ne 'xgboost') {
    $exportModel = if ($Model -eq 'patchtst') { 'patchtst' } else { 'cnn' }
    & $pythonExe $runScript --config $configPath --run-dir $runFolder export --model $exportModel
    if ($LASTEXITCODE -ne 0) { throw 'ONNX export failed. See the error above.' }
}
Write-Output ('Results: ' + $runFolder)
