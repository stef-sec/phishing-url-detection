"""
Hybryda CNN + BiLSTM.

1) CNN wyciąga lokalne wzorce znaków
2) BiLSTM modeluje zależności między tymi wzorcami w sekwencji
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pack_padded_sequence


class CNNBiLSTMClassifier(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = 64,
        num_filters: int = 128,
        kernel_sizes: Sequence[int] = (3, 4, 5),
        hidden_dim: int = 64,
        dropout: float = 0.3,
        pad_idx: int = 0,
    ) -> None:
        super().__init__()
        self.pad_idx = pad_idx
        self.kernel_sizes = tuple(kernel_sizes)

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=embedding_dim,
            padding_idx=pad_idx,
        )
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=embedding_dim,
                    out_channels=num_filters,
                    kernel_size=k,
                    padding=k // 2,  # zachowujemy zbliżoną długość sekwencji
                )
                for k in kernel_sizes
            ]
        )
        self.lstm = nn.LSTM(
            input_size=num_filters * len(kernel_sizes),
            hidden_size=hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        lengths = (x != self.pad_idx).sum(dim=1).cpu()
        lengths = torch.clamp(lengths, min=1)

        emb = self.embedding(x)  # (B, L, E)
        emb_t = emb.transpose(1, 2)  # (B, E, L)

        conv_outs = []
        target_len = emb_t.shape[-1]
        for conv in self.convs:
            h = F.relu(conv(emb_t))
            # Ujednolicenie długości po odd/even kernelach
            if h.shape[-1] != target_len:
                h = F.adaptive_avg_pool1d(h, target_len)
            conv_outs.append(h)

        # (B, filters*K, L) -> (B, L, filters*K)
        features = torch.cat(conv_outs, dim=1).transpose(1, 2)
        features = self.dropout(features)

        packed = pack_padded_sequence(
            features,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, (h_n, _) = self.lstm(packed)
        hidden = torch.cat([h_n[0], h_n[1]], dim=1)
        hidden = self.dropout(hidden)
        logits = self.fc(hidden).squeeze(-1)
        return logits
