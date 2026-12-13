# Pack trained weights into pretrained_models.zip for a GitHub Release.
# Usage (from repo root):
#   .\pack_models.ps1

$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $root

$zipPath = Join-Path $root "pretrained_models.zip"
$staging = Join-Path $root "results\_pack_staging"

if (Test-Path $staging) { Remove-Item $staging -Recurse -Force }
New-Item -ItemType Directory -Force -Path $staging | Out-Null

foreach ($model in @("cnn", "bilstm", "cnn_bilstm")) {
    $src = Join-Path $root "results\$model\best_model.pt"
    if (-not (Test-Path $src)) {
        throw "Missing $src — train the model first."
    }
    $dstDir = Join-Path $staging $model
    New-Item -ItemType Directory -Force -Path $dstDir | Out-Null
    Copy-Item $src (Join-Path $dstDir "best_model.pt")
}

if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Compress-Archive -Path (Join-Path $staging "*") -DestinationPath $zipPath
Remove-Item $staging -Recurse -Force

Write-Host "Created: $zipPath"
Write-Host "Upload this ZIP to a GitHub Release, then set MODEL_ARCHIVE_URL in download_model.py"
