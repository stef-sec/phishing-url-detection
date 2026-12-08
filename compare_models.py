"""
Porównanie trzech modeli na podstawie zapisanych wyników ewaluacji.

Uruchomienie:
    python compare_models.py
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.config import MODEL_NAMES, RESULTS_DIR
from src.metrics import save_json


def load_json(path: Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main() -> int:
    rows = []
    for name in MODEL_NAMES:
        metrics_path = RESULTS_DIR / name / "test_metrics.json"
        train_path = RESULTS_DIR / name / "train_info.json"
        if not metrics_path.exists() or not train_path.exists():
            print(f"Brak wyników dla {name}. Uruchom train.py i evaluate.py.")
            return 1
        metrics = load_json(metrics_path)
        train = load_json(train_path)
        rows.append(
            {
                "model": name,
                "accuracy": metrics["metrics"]["accuracy"],
                "precision": metrics["metrics"]["precision"],
                "recall": metrics["metrics"]["recall"],
                "f1": metrics["metrics"]["f1"],
                "roc_auc": metrics["metrics"]["roc_auc"],
                "fp": metrics["confusion"]["fp"],
                "fn": metrics["confusion"]["fn"],
                "training_seconds": train["training_seconds"],
                "trainable_params": train["trainable_params"],
            }
        )

    out_dir = RESULTS_DIR / "comparison"
    out_dir.mkdir(parents=True, exist_ok=True)
    save_json({"models": rows}, out_dir / "comparison_table.json")

    # Tabela tekstowa
    headers = [
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "fp",
        "fn",
        "train_s",
        "params",
    ]
    print(" | ".join(f"{h:>10}" for h in headers))
    print("-" * 120)
    for r in rows:
        print(
            f"{r['model']:>10} | "
            f"{r['accuracy']:10.4f} | "
            f"{r['precision']:10.4f} | "
            f"{r['recall']:10.4f} | "
            f"{r['f1']:10.4f} | "
            f"{r['roc_auc']:10.4f} | "
            f"{r['fp']:10d} | "
            f"{r['fn']:10d} | "
            f"{r['training_seconds']:10.1f} | "
            f"{r['trainable_params']:10d}"
        )

    names = [r["model"] for r in rows]
    metric_keys = ["accuracy", "precision", "recall", "f1", "roc_auc"]

    # Wykres metryk
    x = np.arange(len(names))
    width = 0.15
    fig, ax = plt.subplots(figsize=(9, 5))
    for i, key in enumerate(metric_keys):
        values = [r[key] for r in rows]
        ax.bar(x + (i - 2) * width, values, width, label=key)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylim(0.98, 1.001)
    ax.set_ylabel("Score")
    ax.set_title("Test metrics comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_dir / "metrics_comparison.png", dpi=150)
    plt.close(fig)

    # Czas treningu
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(names, [r["training_seconds"] for r in rows], color=["#4C78A8", "#F58518", "#54A24B"])
    ax.set_ylabel("Seconds")
    ax.set_title("Training time comparison")
    fig.tight_layout()
    fig.savefig(out_dir / "training_time_comparison.png", dpi=150)
    plt.close(fig)

    print(f"\nZapisano porównanie w: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
