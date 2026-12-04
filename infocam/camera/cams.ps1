# List every camera this PC can open, with its number. Close HoverCam Flex first.
Set-Location $PSScriptRoot
& .\.venv\Scripts\python.exe infocam.py cams
