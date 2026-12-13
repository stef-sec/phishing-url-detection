"""Helpers for saving/loading model checkpoints safely."""

from __future__ import annotations

from typing import Any, Dict

import torch

from src.preprocessing import vocab_hash


def verify_checkpoint_vocab(checkpoint: Dict[str, Any], vocab: Dict[str, int]) -> None:
    """Ensure the checkpoint was trained with the same character vocabulary."""
    expected = vocab_hash(vocab)
    stored = checkpoint.get("vocab_hash")
    if stored is None:
        raise ValueError(
            "Checkpoint has no vocab_hash. Retrain the model after updating "
            "preprocessing, or restore a compatible checkpoint."
        )
    if stored != expected:
        raise ValueError(
            "Vocabulary mismatch between checkpoint and data/processed/vocab.json. "
            "Re-run prepare_data.py and train.py, or download matching weights."
        )
    ckpt_size = checkpoint.get("vocab_size")
    if ckpt_size is not None and int(ckpt_size) != len(vocab):
        raise ValueError(
            f"vocab_size mismatch: checkpoint={ckpt_size}, current={len(vocab)}"
        )


def load_checkpoint(path, map_location) -> Dict[str, Any]:
    """Load checkpoint with weights_only=True when possible."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception:
        # Older PyTorch / unexpected payload: fall back once, then verify vocab.
        return torch.load(path, map_location=map_location, weights_only=False)
