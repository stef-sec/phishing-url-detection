"""
Download pretrained model weights into results/<model>/best_model.pt

Set MODEL_ARCHIVE_URL to a GitHub Release ZIP (or any direct ZIP URL) that
contains:
    cnn/best_model.pt
    bilstm/best_model.pt
    cnn_bilstm/best_model.pt

Example:
    python download_model.py
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path
from typing import Optional
from urllib.error import URLError
from urllib.request import urlretrieve

from src.config import MODEL_NAMES, RESULTS_DIR

# Placeholder: replace with your GitHub Release asset URL after uploading weights.
MODEL_ARCHIVE_URL: Optional[str] = None
# Example:
# MODEL_ARCHIVE_URL = (
#     "https://github.com/<user>/phishing-url-detection/releases/download/"
#     "v1.0/pretrained_models.zip"
# )

ARCHIVE_PATH = RESULTS_DIR / "_download" / "pretrained_models.zip"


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


def main() -> int:
    print("=== Pretrained weights ===")

    # Always report what is already local
    for name in MODEL_NAMES:
        path = RESULTS_DIR / name / "best_model.pt"
        if path.exists():
            size_mb = path.stat().st_size / (1024 * 1024)
            print(f"[OK] {path} ({size_mb:.2f} MB)")
        else:
            print(f"[MISSING] {path}")

    if not MODEL_ARCHIVE_URL:
        print(
            "\nERROR: MODEL_ARCHIVE_URL is not set in download_model.py.\n"
            "Upload a ZIP with results/<model>/best_model.pt to a GitHub Release,\n"
            "then set MODEL_ARCHIVE_URL to the direct download link.\n"
            "Meanwhile you can train locally:\n"
            "  python train.py --model cnn\n"
            "  python train.py --model bilstm\n"
            "  python train.py --model cnn_bilstm"
        )
        return 1

    try:
        download_archive(MODEL_ARCHIVE_URL, ARCHIVE_PATH)
        extracted = extract_weights(ARCHIVE_PATH, RESULTS_DIR)
    except (URLError, OSError, zipfile.BadZipFile, FileNotFoundError) as exc:
        print(f"\nDownload/extract failed: {exc}", file=sys.stderr)
        return 1

    print("Extracted:")
    for path in extracted:
        print(f"  {path}")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
