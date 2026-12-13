"""
URL preprocessing for character-level models.

Steps:
1. Load CSV (URL + label only)
2. Clean rows, normalize URLs, remove near-duplicates
3. Remap labels: 0 = legitimate, 1 = phishing
4. Stratified split 70/15/15 (shared by all models)
5. Build character vocabulary from the training split only
6. Save train/val/test + vocab.json + meta.json
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    MAX_LEN,
    META_PATH,
    PAD_IDX,
    PAD_TOKEN,
    PROCESSED_DIR,
    RANDOM_SEED,
    RAW_CSV_PATH,
    TEST_CSV,
    TEST_RATIO,
    TRAIN_CSV,
    TRAIN_RATIO,
    UNK_IDX,
    UNK_TOKEN,
    VAL_CSV,
    VAL_RATIO,
    VOCAB_PATH,
)

_SCHEME_RE = re.compile(r"^(https?://)", re.IGNORECASE)


def normalize_url(url: str) -> str:
    """Lowercase and strip whitespace for consistent character encoding."""
    return str(url).strip().lower()


def url_dedupe_key(url: str) -> str:
    """
    Near-duplicate key: lowercase, no scheme, no leading www., no trailing slash.
    Example: https://WWW.Example.com/ -> example.com
    """
    key = normalize_url(url)
    key = _SCHEME_RE.sub("", key)
    if key.startswith("www."):
        key = key[4:]
    return key.rstrip("/")


def vocab_hash(vocab: Dict[str, int]) -> str:
    """Stable SHA-256 of the character vocabulary."""
    payload = json.dumps(vocab, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def load_raw_dataframe(csv_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Load raw CSV and keep only URL and label columns."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Missing file: {csv_path}\nRun first: python download_data.py"
        )
    return pd.read_csv(csv_path, usecols=["URL", "label"])


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean data:
    - drop missing labels/URLs before string conversion
    - normalize URLs (lowercase)
    - remove empty / literal 'nan' strings
    - remap PhiUSIIL labels to project convention
    - drop near-duplicates and conflicting labels
    """
    out = df.copy()
    out["label"] = pd.to_numeric(out["label"], errors="coerce")

    before = len(out)
    # Drop NA before astype(str), otherwise missing URL becomes the string "nan"
    out = out.dropna(subset=["URL", "label"])
    out["URL"] = out["URL"].map(normalize_url)
    out = out[out["URL"] != ""]
    out = out[out["URL"] != "nan"]
    out = out[out["label"].isin([0, 1])]

    # Remap: project_label = 1 - original_label
    out["label"] = (1 - out["label"].astype(int)).astype(int)

    out["_key"] = out["URL"].map(url_dedupe_key)
    label_nunique = out.groupby("_key")["label"].nunique()
    conflict_keys = set(label_nunique[label_nunique > 1].index)
    conflict_rows = int(out["_key"].isin(conflict_keys).sum())
    print(
        f"Conflicting near-duplicate keys removed: "
        f"{len(conflict_keys)} keys ({conflict_rows} rows)"
    )
    out = out[~out["_key"].isin(conflict_keys)]
    out = out.drop_duplicates(subset=["_key"], keep="first")
    out = out.drop(columns=["_key"]).reset_index(drop=True)

    print(f"Cleaning: {before} -> {len(out)} rows")
    print("Class distribution (0=legit, 1=phishing):")
    print(out["label"].value_counts().sort_index().to_string())
    return out


def stratified_split(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified train/val/test split (70/15/15)."""
    assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6

    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=seed,
        stratify=df["label"],
    )
    relative_val = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
    train_df, val_df = train_test_split(
        train_val_df,
        test_size=relative_val,
        random_state=seed,
        stratify=train_val_df["label"],
    )

    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    print(
        f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)} "
        f"(seed={seed})"
    )
    return train_df, val_df, test_df


def build_char_vocab(urls: Sequence[str]) -> Dict[str, int]:
    """Build char->index vocabulary from the training split only."""
    counter: Counter[str] = Counter()
    for url in urls:
        counter.update(url)

    vocab: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    for ch, _ in sorted(counter.items(), key=lambda x: (x[0], -x[1])):
        if ch not in vocab:
            vocab[ch] = len(vocab)

    print(f"Vocabulary size (including pad/unk): {len(vocab)}")
    return vocab


def encode_url(
    url: str,
    vocab: Dict[str, int],
    max_len: int = MAX_LEN,
) -> List[int]:
    """Encode a URL into a fixed-length list of character indices."""
    normalized = normalize_url(url)
    ids = [vocab.get(ch, UNK_IDX) for ch in normalized]
    if len(ids) >= max_len:
        return ids[:max_len]
    return ids + [PAD_IDX] * (max_len - len(ids))


def save_split_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df[["URL", "label"]].to_csv(path, index=False)


def prepare_dataset(
    raw_csv: Path = RAW_CSV_PATH,
    processed_dir: Path = PROCESSED_DIR,
) -> Dict:
    """Full data-preparation pipeline and artifact export."""
    processed_dir.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataframe(raw_csv)
    clean_df = clean_dataframe(raw_df)
    train_df, val_df, test_df = stratified_split(clean_df)

    vocab = build_char_vocab(train_df["URL"].tolist())

    save_split_csv(train_df, TRAIN_CSV)
    save_split_csv(val_df, VAL_CSV)
    save_split_csv(test_df, TEST_CSV)

    with open(VOCAB_PATH, "w", encoding="utf-8") as f:
        json.dump(vocab, f, ensure_ascii=False, indent=2)

    meta = {
        "source": "PhiUSIIL (UCI dataset 967)",
        "raw_rows": int(len(raw_df)),
        "clean_rows": int(len(clean_df)),
        "train_rows": int(len(train_df)),
        "val_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "max_len": MAX_LEN,
        "random_seed": RANDOM_SEED,
        "train_ratio": TRAIN_RATIO,
        "val_ratio": VAL_RATIO,
        "test_ratio": TEST_RATIO,
        "label_mapping": {
            "0": "legitimate",
            "1": "phishing",
            "note": "remapped from PhiUSIIL (original 1=legit, 0=phishing)",
        },
        "vocab_size": len(vocab),
        "vocab_hash": vocab_hash(vocab),
        "class_counts_clean": {
            "0": int((clean_df["label"] == 0).sum()),
            "1": int((clean_df["label"] == 1).sum()),
        },
        "url_normalization": "lowercase + near-duplicate key (no scheme/www/trailing slash)",
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Saved: {TRAIN_CSV}")
    print(f"Saved: {VAL_CSV}")
    print(f"Saved: {TEST_CSV}")
    print(f"Saved: {VOCAB_PATH}")
    print(f"Saved: {META_PATH}")
    return meta


def load_vocab(path: Path = VOCAB_PATH) -> Dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
