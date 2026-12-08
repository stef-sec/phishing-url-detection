"""
Bidirectional LSTM do klasyfikacji URL.

Pomysł: model czyta sekwencję znaków w obu kierunkach
i buduje reprezentację zależności sekwencyjnych w URL.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence


class BiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        hidden_dim: int = 64,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )
        self.lstm = nn.LSTM(
            input_size=embedding_dim,
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        # Bidirectional => 2 * hidden_dim
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        # Długości bez paddingu — ważne, żeby LSTM nie „uczył się” z zer
        lengths = (x != self.pad_idx).sum(dim=1).cpu()
        lengths = torch.clamp(lengths, min=1)

        emb = self.embedding(x)
        packed = pack_padded_sequence(
            emb,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)
        # h_n: (2, batch, hidden) -> [forward_final, backward_final]
        hidden = torch.cat([h_n[0], h_n[1]], dim=1)
        hidden = self.dropout(hidden)
        logits = self.fc(hidden).squeeze(-1)
        return logits
