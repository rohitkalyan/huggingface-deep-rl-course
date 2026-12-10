$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot
$runtimeDir = Join-Path $projectRoot 'unit-1\.venv-official\Scripts'
Write-Host 'Sign in to Hugging Face as rohitkalyan619 using the hidden token prompt.'
Write-Host 'Do not paste the token into Codex chat. Adding a Git credential is unnecessary.'
& (Join-Path $runtimeDir 'huggingface-cli.exe') login
& (Join-Path $runtimeDir 'python.exe') (Join-Path $PSScriptRoot 'auth_check.py')
Read-Host 'Press Enter to close this window'
