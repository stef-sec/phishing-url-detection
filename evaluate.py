"""
Evaluate a trained model on the held-out test set.

Example:
    python evaluate.py --model cnn
"""

from __future__ import annotations

import argparse

import torch.nn as nn

from models import build_model
from src.checkpoint_utils import load_checkpoint, verify_checkpoint_vocab
from src.config import BATCH_SIZE, MODEL_NAMES, RESULTS_DIR, TEST_CSV
from src.dataset import create_dataloader
from src.metrics import (
    confusion_counts,
    plot_confusion_matrix,
    plot_roc_curve,
    save_json,
)
from src.preprocessing import load_vocab
from train import evaluate_loader, get_device


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate model on test set")
    parser.add_argument("--model", type=str, required=True, choices=MODEL_NAMES)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument(
        "--allow-unsafe-load",
        action="store_true",
        help="Allow torch.load(weights_only=False) for a trusted legacy checkpoint",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    out_dir = RESULTS_DIR / args.model
    ckpt_path = out_dir / "best_model.pt"

    if not ckpt_path.exists():
        print(f"Missing checkpoint: {ckpt_path}")
        print(f"Train first: python train.py --model {args.model}")
        return 1
    if not TEST_CSV.exists():
        print("Missing test.csv — run: python prepare_data.py")
        return 1

    device = get_device()
    try:
        vocab = load_vocab()
        checkpoint = load_checkpoint(
            ckpt_path, map_location=device, allow_unsafe=args.allow_unsafe_load
        )
        verify_checkpoint_vocab(checkpoint, vocab)
        model = build_model(args.model, vocab_size=checkpoint["vocab_size"]).to(device)
        model.load_state_dict(checkpoint["model_state"])
    except (FileNotFoundError, ValueError, KeyError, RuntimeError) as exc:
        print(f"Cannot load model '{args.model}' from {ckpt_path}:")
        print(str(exc))
        return 1
    model.eval()

    test_loader = create_dataloader(
        TEST_CSV, vocab=vocab, batch_size=args.batch_size, shuffle=False
    )
    criterion = nn.BCEWithLogitsLoss()

    test_loss, metrics, y_true, y_prob = evaluate_loader(
        model, test_loader, criterion, device
    )
    cm = confusion_counts(y_true, y_prob)

    print(f"Model: {args.model}")
    print(f"Device: {device}")
    print(f"test_loss: {test_loss:.4f}")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print(f"Confusion: TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")

    results = {
        "model": args.model,
        "test_loss": test_loss,
        "metrics": metrics,
        "confusion": cm,
        "checkpoint_epoch": checkpoint.get("epoch"),
        "checkpoint_val_f1": checkpoint.get("best_val_f1"),
    }
    save_json(results, out_dir / "test_metrics.json")
    plot_confusion_matrix(
        y_true,
        y_prob,
        out_dir / "confusion_matrix.png",
        title=f"{args.model} — confusion matrix (test)",
    )
    plot_roc_curve(
        y_true,
        y_prob,
        out_dir / "roc_curve.png",
        title=f"{args.model} — ROC (test)",
    )
    print(f"Saved results to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
