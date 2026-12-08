"""
Trening wybranego modelu: cnn | bilstm | cnn_bilstm

Przykład:
    python train.py --model cnn
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.optim import Adam
from tqdm import tqdm

from models import build_model, count_parameters
from src.config import (
    BATCH_SIZE,
    EARLY_STOPPING_PATIENCE,
    LEARNING_RATE,
    MODEL_NAMES,
    NUM_EPOCHS,
    RANDOM_SEED,
    RESULTS_DIR,
    TRAIN_CSV,
    VAL_CSV,
    VOCAB_PATH,
)
from src.dataset import create_dataloader
from src.metrics import compute_binary_metrics, plot_loss_curves, save_json
from src.preprocessing import load_vocab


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
    n_batches = 0
    y_true: List[float] = []
    y_prob: List[float] = []

    for x, y in loader:
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        total_loss += float(loss.item())
        n_batches += 1

        probs = torch.sigmoid(logits).detach().cpu().numpy().tolist()
        y_prob.extend(probs)
        y_true.extend(y.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(n_batches, 1)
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
    n_batches = 0

    for x, y in tqdm(loader, desc="train", leave=False):
        x = x.to(device)
        y = y.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += float(loss.item())
        n_batches += 1

    return total_loss / max(n_batches, 1)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Trening modelu phishing URL")
    parser.add_argument(
        "--model",
        type=str,
        required=True,
        choices=MODEL_NAMES,
        help="Architektura: cnn | bilstm | cnn_bilstm",
    )
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument(
        "--patience",
        type=int,
        default=EARLY_STOPPING_PATIENCE,
        help="Early stopping na podstawie val F1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    set_seed(RANDOM_SEED)

    if not TRAIN_CSV.exists() or not VOCAB_PATH.exists():
        print("Brak danych przetworzonych. Uruchom:")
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
    print(f"Parametry: {params['trainable']:,} trainable / {params['total']:,} total")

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
                "vocab_size": len(vocab),
                "best_val_f1": best_val_f1,
                "epoch": epoch,
                "config": {
                    "batch_size": args.batch_size,
                    "lr": args.lr,
                    "epochs": args.epochs,
                },
            }
            torch.save(checkpoint, best_path)
            print(f"Zapisano najlepszy checkpoint: {best_path}")
        else:
            patience_left -= 1
            print(f"Brak poprawy F1. Patience: {patience_left}")
            if patience_left <= 0:
                print("Early stopping.")
                break

    elapsed = time.perf_counter() - start
    print(f"\nCzas treningu: {elapsed:.1f} s")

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
    }
    save_json(run_info, out_dir / "train_info.json")
    print(json.dumps(run_info, indent=2))
    print(f"Gotowe. Następnie: python evaluate.py --model {args.model}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
