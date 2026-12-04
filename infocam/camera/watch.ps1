# Route B: keep using HoverCam Flex. Every photo Flex saves gets its faces covered in place.
#   powershell -ExecutionPolicy Bypass -File watch.ps1                       (auto-find Flex's folder)
#   powershell -ExecutionPolicy Bypass -File watch.ps1 "C:\path\to\folder"   (or say it yourself)
Set-Location $PSScriptRoot
if (-not (Test-Path .\.venv\Scripts\python.exe)) {
    Write-Host "Not set up yet. Run:  powershell -ExecutionPolicy Bypass -File setup.ps1" -ForegroundColor Red; exit 1
}
$folder = $args[0]
if (-not $folder) {
    Write-Host "Looking for the newest photo saved in the last 15 minutes (take one photo in Flex first)..."
    $since = (Get-Date).AddMinutes(-15)
    $roots = @("$HOME\Pictures", "$HOME\Documents", "$HOME\Desktop", "$HOME\OneDrive", "$HOME\Videos", "$env:PUBLIC") | Where-Object { Test-Path $_ }
    $newest = Get-ChildItem $roots -Recurse -File -Include *.jpg, *.jpeg, *.png, *.bmp -ErrorAction SilentlyContinue |
              Where-Object { $_.LastWriteTime -gt $since -and $_.FullName -notlike "*\infocam\*" } |
              Sort-Object LastWriteTime -Descending | Select-Object -First 1
    if (-not $newest) {
        Write-Host "Didn't find one. In Flex take a photo, then run this again, or pass the folder path." -ForegroundColor Yellow; exit 1
    }
    $folder = $newest.DirectoryName
    Write-Host "Newest photo: $($newest.FullName)"
    $ans = Read-Host "Watch this folder: $folder ? (y/n)"
    if ($ans -ne "y") { exit 1 }
}
& .\.venv\Scripts\python.exe infocam.py watch "$folder" @($args | Select-Object -Skip 1)
