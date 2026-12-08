"""Fabryka modeli — wspólny punkt tworzenia CNN / BiLSTM / hybrid."""

from __future__ import annotations

from typing import Dict

import torch.nn as nn

from models.bilstm import BiLSTMClassifier
from models.cnn import CNNClassifier
from models.cnn_bilstm import CNNBiLSTMClassifier
from src.config import (
    CNN_KERNEL_SIZES,
    CNN_NUM_FILTERS,
    DROPOUT,
    EMBEDDING_DIM,
    LSTM_HIDDEN_DIM,
    PAD_IDX,
)


def build_model(model_name: str, vocab_size: int) -> nn.Module:
    """Tworzy model o wspólnych hiperparametrach dla uczciwego porównania."""
    name = model_name.lower().strip()
    common = {
        "vocab_size": vocab_size,
        "embedding_dim": EMBEDDING_DIM,
        "dropout": DROPOUT,
        "pad_idx": PAD_IDX,
    }

    if name == "cnn":
        return CNNClassifier(
            **common,
            num_filters=CNN_NUM_FILTERS,
            kernel_sizes=CNN_KERNEL_SIZES,
        )
    if name == "bilstm":
        return BiLSTMClassifier(
            **common,
            hidden_dim=LSTM_HIDDEN_DIM,
        )
    if name == "cnn_bilstm":
        return CNNBiLSTMClassifier(
            **common,
            num_filters=CNN_NUM_FILTERS,
            kernel_sizes=CNN_KERNEL_SIZES,
            hidden_dim=LSTM_HIDDEN_DIM,
        )

    raise ValueError(
        f"Nieznany model: {model_name}. Dozwolone: cnn, bilstm, cnn_bilstm"
    )


def count_parameters(model: nn.Module) -> Dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {"total": total, "trainable": trainable}
