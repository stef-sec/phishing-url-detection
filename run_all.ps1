# Train all models under the same settings, then evaluate, baseline, compare.
# Usage (from repo root, with .venv activated):
#   .\run_all.ps1

$ErrorActionPreference = "Stop"

Write-Host "=== prepare_data ==="
python prepare_data.py

foreach ($model in @("cnn", "bilstm", "cnn_bilstm")) {
    Write-Host "=== train $model ==="
    python train.py --model $model
    Write-Host "=== evaluate $model ==="
    python evaluate.py --model $model
}

Write-Host "=== baseline ==="
python baseline.py

Write-Host "=== compare ==="
python compare_models.py

Write-Host "Done. See results/comparison_table.md"
