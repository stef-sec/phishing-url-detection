"""
1D CNN for character-level URL classification.

Idea: local character patterns (domain/path fragments) detected by
convolutional filters with different kernel widths.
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
                )
                for k in kernel_sizes
            ]
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters * len(kernel_sizes), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len)
        lengths = (x != self.pad_idx).sum(dim=1)
        emb = self.embedding(x).transpose(1, 2)  # (batch, emb_dim, seq_len)

        pooled = []
        for conv, kernel_size in zip(self.convs, self.kernel_sizes):
            h = F.relu(conv(emb))  # (batch, filters, L_out)
            l_out = h.shape[-1]
            # Valid window j requires indices [j, j+k) inside the real URL length
            positions = torch.arange(l_out, device=x.device).unsqueeze(0)
            valid_len = (lengths - kernel_size + 1).clamp(min=0).unsqueeze(1)
            valid = positions < valid_len
            h = h.masked_fill(~valid.unsqueeze(1), float("-inf"))
            # If a sample is shorter than the kernel, fall back to zeros
            finite = torch.isfinite(h).any(dim=-1, keepdim=True)
            h = torch.where(finite, h, torch.zeros_like(h))
            pooled.append(h.max(dim=-1).values)

        features = self.dropout(torch.cat(pooled, dim=1))
        return self.fc(features).squeeze(-1)
