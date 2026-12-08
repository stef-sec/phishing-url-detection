"""
PyTorch Dataset / DataLoader dla zakodowanych URL.

Dataset wczytuje CSV (URL, label), koduje znaki przez vocab
i zwraca tensory gotowe do treningu.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset

from src.config import BATCH_SIZE, MAX_LEN, NUM_WORKERS
from src.preprocessing import encode_url, load_vocab


class UrlDataset(Dataset):
    """Zbiór URL jako sekwencje indeksów znaków + etykieta binarna."""

    def __init__(
        self,
        csv_path: Path,
        vocab: Dict[str, int],
        max_len: int = MAX_LEN,
    ) -> None:
        self.df = pd.read_csv(csv_path)
        if "URL" not in self.df.columns or "label" not in self.df.columns:
            raise ValueError(f"Oczekiwano kolumn URL i label w {csv_path}")
        self.vocab = vocab
        self.max_len = max_len

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        row = self.df.iloc[index]
        url = str(row["URL"])
        label = float(row["label"])

        encoded = encode_url(url, self.vocab, self.max_len)
        x = torch.tensor(encoded, dtype=torch.long)
        y = torch.tensor(label, dtype=torch.float32)
        return x, y


def create_dataloader(
    csv_path: Path,
    vocab: Optional[Dict[str, int]] = None,
    batch_size: int = BATCH_SIZE,
    shuffle: bool = False,
    max_len: int = MAX_LEN,
) -> DataLoader:
    """Tworzy DataLoader dla wskazanego pliku CSV (train/val/test)."""
    if vocab is None:
        vocab = load_vocab()

    dataset = UrlDataset(csv_path=csv_path, vocab=vocab, max_len=max_len)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=NUM_WORKERS,
    )
