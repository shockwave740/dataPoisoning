# INFOCAM one-time setup for Windows. Run from inside the camera folder:
#   powershell -ExecutionPolicy Bypass -File setup.ps1
Set-Location $PSScriptRoot

function Fail($msg) { Write-Host "`nSETUP STOPPED: $msg" -ForegroundColor Red; exit 1 }

# 1. find a usable Python (3.12 preferred, 3.10-3.13 fine)
$ver = $null
if (Get-Command py -ErrorAction SilentlyContinue) {
    foreach ($v in "3.12", "3.13", "3.11", "3.10") {
        & py "-$v" -c "import sys" 2>$null
        if ($LASTEXITCODE -eq 0) { $ver = $v; break }
    }
}
if (-not $ver) {
    Write-Host "Pythons found on this PC:"; & py -0 2>$null
    Fail "No Python 3.10-3.13 installed. Install Python 3.12 (Windows installer 64-bit) from https://www.python.org/downloads/ , tick 'Add python.exe to PATH', then run this again."
}
Write-Host "Using Python $ver"

# 2. private environment
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    & py "-$ver" -m venv .venv
    if (-not (Test-Path .\.venv\Scripts\python.exe)) { Fail "could not create .venv" }
}
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path

# 3. packages
& $py -m pip install --upgrade pip;                          if ($LASTEXITCODE) { Fail "pip upgrade failed" }
& $py -m pip install -r requirements.txt;                    if ($LASTEXITCODE) { Fail "package install failed (copy the red text above)" }
& $py -m pip install --no-deps invisible-watermark;          if ($LASTEXITCODE) { Fail "watermark install failed" }

# 4. face models (already in the kit; downloads only if missing)
& $py ..\scrubber\get_models.py;                             if ($LASTEXITCODE) { Fail "model download failed" }

Write-Host "`nSetup done. Start the camera with:  powershell -ExecutionPolicy Bypass -File start.ps1" -ForegroundColor Green
