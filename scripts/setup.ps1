# One-step setup on Windows: venv + packages + Elliptic dataset download + test run.
# VS Code: Terminal > Run Task > "Setup: venv + install + download data"
# PowerShell:  powershell -ExecutionPolicy Bypass -File scripts\setup.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

function Find-Python {
    $candidates = @()
    foreach ($cmd in @("python", "python3")) {
        $c = Get-Command $cmd -ErrorAction SilentlyContinue
        if ($c -and $c.Source -notlike "*WindowsApps*") { $candidates += $c.Source }
    }
    $py = Get-Command py -ErrorAction SilentlyContinue
    if ($py) { $candidates += (& py -3 -c "import sys; print(sys.executable)") }
    $candidates += @(
        "$env:USERPROFILE\miniconda3\python.exe", "$env:USERPROFILE\anaconda3\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python313\python.exe", "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe",
        "$env:LOCALAPPDATA\Programs\Python\Python311\python.exe"
    )
    foreach ($p in $candidates) {
        if ($p -and (Test-Path $p)) {
            $ok = & $p -c "import sys; print(int(sys.version_info >= (3, 10)))"
            if ($ok -eq "1") { return $p }
        }
    }
    return $null
}

$venvPy = ".venv\Scripts\python.exe"
if (-not (Test-Path $venvPy)) {
    $python = Find-Python
    if (-not $python) {
        Write-Host "No Python 3.10+ found. Install it with:  winget install Python.Python.3.12  then re-run." -ForegroundColor Red
        exit 1
    }
    # --system-site-packages: reuse a torch that is already installed in the base Python
    Write-Host "Creating .venv from $python"
    & $python -m venv --system-site-packages .venv
}
& $venvPy -m pip install --upgrade pip --quiet
# find_spec writes nothing to stderr (a failing "import torch" would, and with
# ErrorActionPreference=Stop, PowerShell 5.1 turns redirected stderr into an error)
& $venvPy -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)"
if ($LASTEXITCODE -ne 0) {
    Write-Host "Installing CPU PyTorch..."
    & $venvPy -m pip install torch --index-url https://download.pytorch.org/whl/cpu
}
& $venvPy -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "pip install failed" }

Write-Host "`nDownloading + caching the Elliptic dataset (~700 MB of CSV, one time)..."
& $venvPy -W ignore -c "import sys; sys.path.insert(0, '.'); from gnnfraud.data import load; d = load(); print('elliptic OK:', d.num_nodes, 'nodes,', d.edge_index.shape[1], 'edges')"
if ($LASTEXITCODE -ne 0) { throw "dataset download failed" }

& $venvPy -W ignore -c "import torch, torch_geometric, xgboost, sklearn; print('torch', torch.__version__, '| pyg', torch_geometric.__version__, '| cuda', torch.cuda.is_available())"
Write-Host "`nDone. In VS Code: F5 > '1. Run full experiment' (or Terminal > Run Task > 'Run full experiment')." -ForegroundColor Green
