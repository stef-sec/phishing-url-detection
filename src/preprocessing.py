"""
Przygotowanie danych URL do modeli znakowych (character-level).

Kroki:
1. Wczytanie CSV (tylko URL + label)
2. Czyszczenie i usunięcie duplikatów
3. Remap etykiet: 0 = legitimate, 1 = phishing
4. Stratified split 70/15/15 (ten sam dla wszystkich modeli)
5. Budowa słownika znaków TYLKO na zbiorze train (bez wycieku z testu)
6. Zapis train/val/test + vocab.json + meta.json
"""

from __future__ import annotations

import json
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


def load_raw_dataframe(csv_path: Path = RAW_CSV_PATH) -> pd.DataFrame:
    """Wczytuje surowy CSV i zostawia wyłącznie kolumny URL oraz label."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Brak pliku: {csv_path}\nUruchom najpierw: python download_data.py"
        )

    df = pd.read_csv(csv_path, usecols=["URL", "label"])
    return df


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """
    Czyści dane:
    - usuwa braki / puste URL
    - usuwa dokładne duplikaty URL
    - remapuje etykiety PhiUSIIL -> konwencja projektu
      oryginał: 1=legitimate, 0=phishing
      projekt:  0=legitimate, 1=phishing
    """
    out = df.copy()
    out["URL"] = out["URL"].astype(str).str.strip()
    out["label"] = pd.to_numeric(out["label"], errors="coerce")

    before = len(out)
    out = out.dropna(subset=["URL", "label"])
    out = out[out["URL"] != ""]
    out = out[out["label"].isin([0, 1])]

    # Remap: project_label = 1 - original_label
    out["label"] = (1 - out["label"].astype(int)).astype(int)

    # Duplikaty URL — zostawiamy pierwsze wystąpienie
    out = out.drop_duplicates(subset=["URL"], keep="first")
    out = out.reset_index(drop=True)

    print(f"Czyszczenie: {before} -> {len(out)} wierszy")
    print("Rozkład klas (0=legit, 1=phishing):")
    print(out["label"].value_counts().sort_index().to_string())
    return out


def stratified_split(
    df: pd.DataFrame,
    seed: int = RANDOM_SEED,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Dzieli dane na train/val/test z zachowaniem proporcji klas.
    Najpierw oddzielamy test (15%), potem val z pozostałości (15% całości).
    """
    assert abs(TRAIN_RATIO + VAL_RATIO + TEST_RATIO - 1.0) < 1e-6

    train_val_df, test_df = train_test_split(
        df,
        test_size=TEST_RATIO,
        random_state=seed,
        stratify=df["label"],
    )

    # val ma stanowić VAL_RATIO całej próby, więc z train_val bierzemy:
    # VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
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
    """
    Buduje słownik znak -> indeks wyłącznie na podstawie train.
    Indeksy 0/1 zarezerwowane dla <pad> / <unk>.
    """
    counter: Counter[str] = Counter()
    for url in urls:
        counter.update(url)

    vocab: Dict[str, int] = {PAD_TOKEN: PAD_IDX, UNK_TOKEN: UNK_IDX}
    # Sortowanie dla stabilnej kolejności (reprodukowalność)
    for ch, _ in sorted(counter.items(), key=lambda x: (x[0], -x[1])):
        if ch not in vocab:
            vocab[ch] = len(vocab)

    print(f"Rozmiar słownika (łącznie z pad/unk): {len(vocab)}")
    return vocab


def encode_url(
    url: str,
    vocab: Dict[str, int],
    max_len: int = MAX_LEN,
) -> List[int]:
    """Koduje URL do listy indeksów o stałej długości max_len (pad/truncate)."""
    ids = [vocab.get(ch, UNK_IDX) for ch in url]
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
    """Pełny pipeline przygotowania danych + zapis artefaktów."""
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
        "class_counts_clean": {
            "0": int((clean_df["label"] == 0).sum()),
            "1": int((clean_df["label"] == 1).sum()),
        },
    }
    with open(META_PATH, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"Zapisano: {TRAIN_CSV}")
    print(f"Zapisano: {VAL_CSV}")
    print(f"Zapisano: {TEST_CSV}")
    print(f"Zapisano: {VOCAB_PATH}")
    print(f"Zapisano: {META_PATH}")
    return meta


def load_vocab(path: Path = VOCAB_PATH) -> Dict[str, int]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
