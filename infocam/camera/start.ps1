# Start the face-covering camera. It picks the camera automatically (press n in the window to switch).
# Extra options pass through, e.g.:
#   powershell -ExecutionPolicy Bypass -File start.ps1 --cam 0          (force a camera)
#   powershell -ExecutionPolicy Bypass -File start.ps1 --faces black    (black boxes)
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    Write-Host "Not set up yet. Run:  powershell -ExecutionPolicy Bypass -File setup.ps1" -ForegroundColor Red; exit 1
}
& .\.venv\Scripts\python.exe infocam.py live @args
