#!/usr/bin/env bash
# Train all models under the same settings, then evaluate, baseline, compare.
# Usage (from repo root, with .venv activated):
#   bash run_all.sh

set -euo pipefail

echo "=== prepare_data ==="
python prepare_data.py

for model in cnn bilstm cnn_bilstm; do
  echo "=== train ${model} ==="
  python train.py --model "${model}"
  echo "=== evaluate ${model} ==="
  python evaluate.py --model "${model}"
done

echo "=== baseline ==="
python baseline.py

echo "=== compare ==="
python compare_models.py

echo "Done. See results/comparison_table.md"
