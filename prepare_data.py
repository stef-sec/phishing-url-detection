"""
Uruchamia pipeline preprocessingu i zapisuje artefakty w data/processed/.

Uruchomienie:
    python download_data.py
    python prepare_data.py
"""

from __future__ import annotations

import json
import sys

from src.preprocessing import prepare_dataset


def main() -> int:
    print("=== Przygotowanie danych (clean + split + vocab) ===")
    try:
        meta = prepare_dataset()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print()
    print("Podsumowanie meta.json:")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
