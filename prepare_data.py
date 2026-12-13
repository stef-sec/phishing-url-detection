"""
Run the preprocessing pipeline and save artifacts under data/processed/.

Usage:
    python download_data.py
    python prepare_data.py
"""

from __future__ import annotations

import json
import sys

from src.preprocessing import prepare_dataset


def main() -> int:
    print("=== Data preparation (clean + near-dedupe + split + vocab) ===")
    try:
        meta = prepare_dataset()
    except FileNotFoundError as exc:
        print(str(exc), file=sys.stderr)
        return 1

    print()
    print("meta.json summary:")
    print(json.dumps(meta, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
