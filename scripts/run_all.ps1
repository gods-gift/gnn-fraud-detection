# One-step run: setup if needed, run tests, run the full experiment.
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1           # full
#   powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1 -Quick    # ~10 min smoke run
param([switch]$Quick)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root
if (-not (Test-Path ".venv\Scripts\python.exe") -or -not (Test-Path "data\elliptic.npz")) {
    & powershell -NoProfile -ExecutionPolicy Bypass -File scripts\setup.ps1
    if ($LASTEXITCODE -ne 0) { exit 1 }
}
& .venv\Scripts\python.exe -m pytest -q -W ignore tests
if ($LASTEXITCODE -ne 0) { Write-Host "Tests failed" -ForegroundColor Red; exit 1 }
$extra = @()
if ($Quick) { $extra = @("--quick", "--out", "results/quick") }
& .venv\Scripts\python.exe -u -W ignore scripts\run_experiment.py @extra
