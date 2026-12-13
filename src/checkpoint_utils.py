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


class CheckpointLoadError(ValueError):
    """Raised when a checkpoint cannot be loaded safely."""


def _short_reason(exc: Exception) -> str:
    lines = str(exc).strip().splitlines()
    return f"{type(exc).__name__}: {lines[0] if lines else ''}"


def load_checkpoint(path, map_location, allow_unsafe: bool = False) -> Dict[str, Any]:
    """
    Load a checkpoint with torch.load(weights_only=True).

    weights_only=False executes arbitrary pickle code, so it is used only when
    the caller passes allow_unsafe=True (CLI flag --allow-unsafe-load) for a
    trusted legacy file.
    """
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        if not allow_unsafe:
            raise CheckpointLoadError(
                f"Cannot load checkpoint safely (weights_only=True): {path}\n"
                f"Reason: {_short_reason(exc)}\n"
                "Re-download the weights (python download_model.py) or retrain "
                "(python train.py --model <name>). For a trusted legacy "
                "checkpoint only, rerun with --allow-unsafe-load."
            ) from exc
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except Exception as exc:
        raise CheckpointLoadError(
            f"Cannot load checkpoint: {path}\n"
            f"Reason: {_short_reason(exc)}\n"
            "Re-download the weights (python download_model.py) or retrain "
            "(python train.py --model <name>)."
        ) from exc
