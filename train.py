"""
Train a selected model: cnn | bilstm | cnn_bilstm

Example:
    python train.py --model cnn
"""

from __future__ import annotations

import argparse
import json
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from models import build_model, count_parameters
from src.config import (
    BATCH_SIZE,
    CNN_KERNEL_SIZES,
    CNN_NUM_FILTERS,
    DROPOUT,
    EARLY_STOPPING_PATIENCE,
    EMBEDDING_DIM,
    LEARNING_RATE,
    LSTM_HIDDEN_DIM,
    MAX_LEN,
    MODEL_NAMES,
    NUM_EPOCHS,
    PAD_IDX,
    RANDOM_SEED,
    RESULTS_DIR,
    TRAIN_CSV,
    VAL_CSV,
    VOCAB_PATH,
)
from src.dataset import create_dataloader
from src.metrics import compute_binary_metrics, plot_loss_curves, save_json
from src.preprocessing import load_vocab, vocab_hash


def set_seed(seed: int = RANDOM_SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    device: torch.device,
) -> Tuple[float, Dict[str, float], List[float], List[float]]:
    model.eval()
    total_loss = 0.0
    total_examples = 0
    y_true: List[float] = []
    y_prob: List[float] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        batch_size = int(x.size(0))
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

        probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()
        y_prob.extend(probs)
        y_true.extend(y.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(total_examples, 1)
    metrics = compute_binary_metrics(y_true, y_prob)
    return avg_loss, metrics, y_true, y_prob


def train_one_epoch(
    model: nn.Module,
    loader,
    criterion: nn.Module,
    optimizer: Adam,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    total_examples = 0

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        batch_size = int(x.size(0))
        total_loss += float(loss.item()) * batch_size
        total_examples += batch_size

    return total_loss / max(total_examples, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train phishing URL model")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=MODEL_NAMES,
        help="Architecture: cnn | bilstm | cnn_bilstm",
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help="Early stopping patience on validation F1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(RANDOM_SEED)

    if not TRAIN_CSV.exists() or not VOCAB_PATH.exists():
        print("Processed data missing. Run:")
        print("  python download_data.py")
        print("  python prepare_data.py")
        return 1

    device = get_device()
    print(f"Model: {args.model}")
    print(f"Device: {device}")
    if device.type == "cuda":
        print(f"GPU: {torch.cuda.get_device_name(0)}")

    vocab = load_vocab()
    train_loader = create_dataloader(
        TRAIN_CSV, vocab=vocab, batch_size=args.batch_size, shuffle=True
    )
    val_loader = create_dataloader(
        VAL_CSV, vocab=vocab, batch_size=args.batch_size, shuffle=False
    )

    model = build_model(args.model, vocab_size=len(vocab)).to(device)
    params = count_parameters(model)
    print(f"Parameters: {params['trainable']:,} trainable / {params['total']:,} total")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = Adam(model.parameters(), lr=args.lr)

    out_dir = RESULTS_DIR / args.model
    out_dir.mkdir(parents=True, exist_ok=True)
    best_path = out_dir / "best_model.pt"

    history = {
        "train_loss": [],
        "val_loss": [],
        "val_f1": [],
        "val_recall": [],
        "val_accuracy": [],
    }

    model_config = {
        "model_name": args.model,
        "vocab_size": len(vocab),
        "embedding_dim": EMBEDDING_DIM,
        "cnn_num_filters": CNN_NUM_FILTERS,
        "cnn_kernel_sizes": list(CNN_KERNEL_SIZES),
        "lstm_hidden_dim": LSTM_HIDDEN_DIM,
        "dropout": DROPOUT,
        "pad_idx": PAD_IDX,
        "max_len": MAX_LEN,
    }

    best_val_f1 = -1.0
    patience_left = args.patience
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        print(f"\n=== Epoch {epoch}/{args.epochs} ===")
        train_loss = train_one_epoch(
            model, train_loader, criterion, optimizer, device
        )
        val_loss, val_metrics, _, _ = evaluate_loader(
            model, val_loader, criterion, device
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_f1"].append(val_metrics["f1"])
        history["val_recall"].append(val_metrics["recall"])
        history["val_accuracy"].append(val_metrics["accuracy"])

        print(
            f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
            f"val_acc={val_metrics['accuracy']:.4f} | "
            f"val_f1={val_metrics['f1']:.4f} | "
            f"val_recall={val_metrics['recall']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            patience_left = args.patience
            checkpoint = {
                "model_name": args.model,
                "model_state": model.state_dict(),
                "vocab": vocab,
                "vocab_hash": vocab_hash(vocab),
                "vocab_size": len(vocab),
                "model_config": model_config,
                "best_val_f1": best_val_f1,
                "epoch": epoch,
                "train_config": {
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "epochs": args.epochs,
                    "seed": RANDOM_SEED,
                },
            }
            torch.save(checkpoint, best_path)
            print(f"Saved best checkpoint: {best_path}")
        else:
            patience_left -= 1
            print(f"No F1 improvement. Patience: {patience_left}")
            if patience_left <= 0:
                print("Early stopping.")
                break

    elapsed = time.perf_counter() - start
    print(f"\nTraining time: {elapsed:.1f} s")

    save_json(history, out_dir / "history.json")
    plot_loss_curves(
        history,
        out_dir / "loss_curves.png",
        title=f"{args.model} — train/val loss",
    )

    run_info = {
        "model": args.model,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
        "trainable_params": params["trainable"],
        "epochs_ran": len(history["train_loss"]),
        "best_val_f1": best_val_f1,
        "training_seconds": elapsed,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "seed": RANDOM_SEED,
        "vocab_hash": vocab_hash(vocab),
    }
    save_json(run_info, out_dir / "train_info.json")
    print(json.dumps(run_info, indent=2))
    print(f"Done. Next: python evaluate.py --model {args.model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
