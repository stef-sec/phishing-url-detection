"""Metryki klasyfikacji binarnej i proste wizualizacje."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_binary_metrics(
    y_true: Iterable[float],
    y_prob: Iterable[float],
    threshold: float = 0.5,
) -> Dict[str, float]:
    """
    Liczy Accuracy, Precision, Recall, F1, ROC-AUC.
    Recall jest szczególnie ważny dla klasy phishing (1).
    """
    y_true_arr = np.asarray(list(y_true), dtype=np.float64)
    y_prob_arr = np.asarray(list(y_prob), dtype=np.float64)
    y_pred = (y_prob_arr >= threshold).astype(np.int32)
    y_true_int = y_true_arr.astype(np.int32)

    metrics = {
        "accuracy": float(accuracy_score(y_true_int, y_pred)),
        "precision": float(
            precision_score(y_true_int, y_pred, zero_division=0)
        ),
        "recall": float(recall_score(y_true_int, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_int, y_pred, zero_division=0)),
    }
    # ROC-AUC wymaga obu klas w y_true
    if len(np.unique(y_true_int)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true_int, y_prob_arr))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def confusion_counts(
    y_true: Iterable[float],
    y_prob: Iterable[float],
    threshold: float = 0.5,
) -> Dict[str, int]:
    y_true_arr = np.asarray(list(y_true), dtype=np.int32)
    y_pred = (np.asarray(list(y_prob)) >= threshold).astype(np.int32)
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()
    return {
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def plot_confusion_matrix(
    y_true: Iterable[float],
    y_prob: Iterable[float],
    output_path: Path,
    threshold: float = 0.5,
    title: str = "Confusion matrix",
) -> None:
    y_true_arr = np.asarray(list(y_true), dtype=np.int32)
    y_pred = (np.asarray(list(y_prob)) >= threshold).astype(np.int32)
    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=["Legit (0)", "Phish (1)"],
        yticklabels=["Legit (0)", "Phish (1)"],
        ylabel="True label",
        xlabel="Predicted label",
        title=title,
    )
    thresh = cm.max() / 2.0 if cm.max() else 0.5
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_roc_curve(
    y_true: Iterable[float],
    y_prob: Iterable[float],
    output_path: Path,
    title: str = "ROC curve",
) -> None:
    y_true_arr = np.asarray(list(y_true), dtype=np.int32)
    y_prob_arr = np.asarray(list(y_prob), dtype=np.float64)
    if len(np.unique(y_true_arr)) < 2:
        return
    fpr, tpr, _ = roc_curve(y_true_arr, y_prob_arr)
    auc = roc_auc_score(y_true_arr, y_prob_arr)

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.4f}")
    ax.plot([0, 1], [0, 1], linestyle="--", color="gray")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_loss_curves(
    history: Dict[str, List[float]],
    output_path: Path,
    title: str = "Training curves",
) -> None:
    epochs = list(range(1, len(history["train_loss"]) + 1))
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(epochs, history["train_loss"], label="train_loss")
    ax.plot(epochs, history["val_loss"], label="val_loss")
    if "val_f1" in history:
        ax2 = ax.twinx()
        ax2.plot(
            epochs,
            history["val_f1"],
            label="val_f1",
            color="green",
            linestyle="--",
        )
        ax2.set_ylabel("Val F1")
        if history["val_f1"]:
            ax2.set_ylim(min(history["val_f1"]) - 0.001, 1.0)
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, loc="best")
    else:
        ax.legend(loc="best")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title(title)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_json(data: Dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
