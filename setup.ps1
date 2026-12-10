$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$runtimePath = Join-Path $PSScriptRoot '.tools\cpython311\python.exe'
$venvPath = Join-Path $PSScriptRoot 'unit-1\.venv-official'
if (-not (Test-Path -LiteralPath (Join-Path $venvPath 'Scripts\python.exe'))) {
    if (Test-Path -LiteralPath $runtimePath) {
        & $runtimePath -m venv $venvPath
    } else {
        & py -3.11 -m venv $venvPath
    }
    if ($LASTEXITCODE -ne 0) { throw 'Python 3.11 is required. Install it from python.org, then rerun setup.ps1.' }
}
$venvPython = Join-Path $venvPath 'Scripts\python.exe'
& $venvPython -m pip install --extra-index-url https://download.pytorch.org/whl/cpu -r (Join-Path $PSScriptRoot 'course-certification\requirements.lock.txt')
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
Write-Host 'Environment ready. See README.md for evaluation and artifact preparation commands.'
