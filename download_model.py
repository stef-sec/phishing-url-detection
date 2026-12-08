"""
Pomocniczy skrypt / instrukcja pobrania wytrenowanych wag.

W tym projekcie wagi powstają lokalnie po treningu:
    python train.py --model cnn
    python train.py --model bilstm
    python train.py --model cnn_bilstm

Oczekiwane pliki:
    results/cnn/best_model.pt
    results/bilstm/best_model.pt
    results/cnn_bilstm/best_model.pt

Pliki .pt są domyślnie w .gitignore (mogą być duże).
Jeśli prowadzący wymaga osobnego download_model.py:
- trzymaj wagi poza GitHubem (np. Google Drive / OneDrive),
- wstaw poniżej swój URL i odkomentuj sekcję DOWNLOAD.
"""

from __future__ import annotations

from pathlib import Path

from src.config import MODEL_NAMES, RESULTS_DIR

# Opcjonalnie: wstaw publiczny link do archiwum z wagami
MODEL_ARCHIVE_URL = None  # np. "https://example.com/phishing-models.zip"


def main() -> int:
    print("=== Wytrenowane modele ===")
    missing = []
    for name in MODEL_NAMES:
        path = RESULTS_DIR / name / "best_model.pt"
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[OK] {path} ({size_mb:.2f} MB)")
        else:
            print(f"[MISSING] {path}")
            missing.append(name)

    if not missing:
        print("\nWszystkie modele są dostępne lokalnie.")
        return 0

    print("\nBrakujące modele. Wytrenuj je lokalnie:")
    for name in missing:
        print(f"  python train.py --model {name}")

    if MODEL_ARCHIVE_URL:
        print(f"\nAlternatywnie pobierz archiwum: {MODEL_ARCHIVE_URL}")
    else:
        print(
            "\nJeśli udostępniasz wagi online, ustaw MODEL_ARCHIVE_URL "
            "w download_model.py i dodaj logikę pobierania."
        )
    return 1 if missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
