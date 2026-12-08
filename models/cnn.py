"""
1D CNN do klasyfikacji URL na poziomie znaków.

Pomysł: lokalne wzorce znaków (np. fragmenty domeny, ścieżki)
wykrywane przez filtry splotowe o różnych szerokościach.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNNClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: Sequence[int] = (3, 4, 5),
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )

        # Kilka równoległych Conv1d: różne rozmiary okna (n-gramy znaków)
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embedding_dim,
                    out_channels=num_filters,
                    kernel_size=k,
                )
                for k in kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len) -> emb: (batch, seq_len, emb_dim)
        emb = self.embedding(x)
        # Conv1d oczekuje (batch, channels, seq_len)
        emb = emb.transpose(1, 2)

        # Dla każdego kernela: ReLU + global max pooling po długości sekwencji
        pooled = []
        for conv in self.convs:
            h = F.relu(conv(emb))
            h = F.max_pool1d(h, kernel_size=h.shape[-1]).squeeze(-1)
            pooled.append(h)

        features = torch.cat(pooled, dim=1)
        features = self.dropout(features)
        # Logit (bez sigmoid) — pasuje do BCEWithLogitsLoss
        logits = self.fc(features).squeeze(-1)
        return logits
