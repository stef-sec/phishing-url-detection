"""
Download pretrained model weights into results/<model>/best_model.pt

Weights come from GitHub Release v1.0 (pretrained_models.zip), which contains:
    cnn/best_model.pt
    bilstm/best_model.pt
    cnn_bilstm/best_model.pt

The downloaded ZIP is deleted after successful extraction unless
--keep-archive is passed.

Example:
    python download_model.py
    python download_model.py --keep-archive
"""

from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlretrieve

from src.config import MODEL_NAMES, RESULTS_DIR

# Direct GitHub Release asset URL for pretrained weights ZIP.
MODEL_ARCHIVE_URL = (
    "https://github.com/stef-sec/phishing-url-detection/releases/download/"
    "v1.0/pretrained_models.zip"
)

ARCHIVE_PATH = RESULTS_DIR / "_download" / "pretrained_models.zip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download pretrained weights")
    parser.add_argument(
        "--keep-archive",
        action="store_true",
        help=f"Keep the downloaded ZIP at {ARCHIVE_PATH}",
    )
    return parser.parse_args()


def _progress(block_num: int, block_size: int, total_size: int) -> None:
    downloaded = block_num * block_size
    if total_size > 0:
        percent = min(100.0, 100.0 * downloaded / total_size)
        print(f"\rDownload progress: {percent:5.1f}%", end="", flush=True)
    else:
        print(f"\rDownloaded: {downloaded} bytes", end="", flush=True)


def download_archive(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading: {url}")
    print(f"Destination: {destination}")
    urlretrieve(url, destination, reporthook=_progress)
    print()


def extract_weights(zip_path: Path, results_dir: Path) -> list[str]:
    extracted = []
    with zipfile.ZipFile(zip_path, "r") as archive:
        names = archive.namelist()
        for model_name in MODEL_NAMES:
            candidates = [
                n
                for n in names
                if n.replace("\\", "/").endswith(f"{model_name}/best_model.pt")
                or n.replace("\\", "/").endswith(f"{model_name}.pt")
            ]
            if not candidates:
                raise FileNotFoundError(
                    f"Archive has no weights for model '{model_name}'. "
                    f"Entries: {names[:20]}..."
                )
            member = candidates[0]
            target = results_dir / model_name / "best_model.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, open(target, "wb") as dst:
                dst.write(src.read())
            extracted.append(str(target))
    return extracted


def remove_archive(path: Path) -> None:
    path.unlink(missing_ok=True)
    try:
        path.parent.rmdir()
    except OSError:
        pass  # directory not empty or already gone


def main() -> int:
    args = parse_args()
    print("=== Pretrained weights ===")

    # Always report what is already local
    for name in MODEL_NAMES:
        path = RESULTS_DIR / name / "best_model.pt"
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[OK] {path} ({size_mb:.2f} MB)")
        else:
            print(f"[MISSING] {path}")

    try:
        download_archive(MODEL_ARCHIVE_URL, ARCHIVE_PATH)
        extracted = extract_weights(ARCHIVE_PATH, RESULTS_DIR)
    except (URLError, OSError, zipfile.BadZipFile, FileNotFoundError) as exc:
        print(f"\nDownload/extract failed: {exc}", file=sys.stderr)
        return 1

    print("Extracted:")
    for path in extracted:
        print(f"  {path}")

    if args.keep_archive:
        print(f"Archive kept: {ARCHIVE_PATH}")
    else:
        remove_archive(ARCHIVE_PATH)
        print(f"Removed archive: {ARCHIVE_PATH}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
