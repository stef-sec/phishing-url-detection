"""
Measure URL-format shortcuts in the prepared PhiUSIIL splits.

Counts how many URLs end with "/" or use http:// / https:// and which
fraction of each group is labelled phishing (train + val + test combined).

Example:
    python analysis/dataset_bias.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TEST_CSV, TRAIN_CSV, VAL_CSV  # noqa: E402


def describe(name: str, mask: pd.Series, labels: pd.Series) -> None:
    total = int(mask.sum())
    phishing = int(labels[mask].sum())
    share = phishing / total if total else float("nan")
    print(f"{name:<22} n={total:>7}  phishing={phishing:>7}  share={share:.4f}")


def main() -> int:
    paths = [TRAIN_CSV, VAL_CSV, TEST_CSV]
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        print(f"Missing processed files: {missing}. Run: python prepare_data.py")
        return 1

    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    urls = df["URL"].astype(str)
    labels = df["label"].astype(int)

    print(f"All prepared URLs: n={len(df)}  phishing share={labels.mean():.4f}")
    describe("ends with '/'", urls.str.endswith("/"), labels)
    describe("no trailing '/'", ~urls.str.endswith("/"), labels)
    describe("scheme http://", urls.str.startswith("http://"), labels)
    describe("scheme https://", urls.str.startswith("https://"), labels)
    describe(
        "https:// and no '/'",
        urls.str.startswith("https://") & ~urls.str.endswith("/"),
        labels,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
