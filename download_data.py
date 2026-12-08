"""
Pobiera zbiór PhiUSIIL z UCI Machine Learning Repository.

Uruchomienie:
    python download_data.py

Pełnego CSV nie commitujemy do GitHub/Moodle — tylko ten skrypt + sample.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

import requests

from src.config import RAW_CSV_PATH, RAW_DIR, RAW_ZIP_PATH, UCI_ZIP_URL


def download_file(url: str, destination: Path) -> None:
    """Pobiera plik z URL i zapisuje na dysk (ze statusem postępu)."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Pobieranie: {url}")
    print(f"Docelowo:   {destination}")

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", 0))
        downloaded = 0
        chunk_size = 1024 * 1024  # 1 MB

        with open(destination, "wb") as out:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if not chunk:
                    continue
                out.write(chunk)
                downloaded += len(chunk)
                if total:
                    percent = 100.0 * downloaded / total
                    print(f"\rPostęp: {percent:5.1f}% ({downloaded}/{total} B)", end="")
                else:
                    print(f"\rPobrano: {downloaded} B", end="")
        print()


def extract_csv(zip_path: Path, raw_dir: Path) -> Path:
    """Rozpakowuje ZIP i zwraca ścieżkę do CSV."""
    with zipfile.ZipFile(zip_path, "r") as archive:
        names = archive.namelist()
        print(f"Zawartość ZIP: {names}")
        archive.extractall(raw_dir)

    csv_files = list(raw_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError("Po rozpakowaniu nie znaleziono pliku CSV.")
    return csv_files[0]


def main() -> int:
    print("=== PhiUSIIL — pobieranie danych ===")
    print("Źródło: UCI ML Repository (dataset 967), licencja CC BY 4.0")
    print("Artykuł: Prasad & Chandra, Computers & Security, 2024")
    print()

    RAW_DIR.mkdir(parents=True, exist_ok=True)

    if RAW_CSV_PATH.exists():
        size_mb = RAW_CSV_PATH.stat().st_size / (1024 * 1024)
        print(f"CSV już istnieje: {RAW_CSV_PATH} ({size_mb:.1f} MB)")
        print("Pomijam pobieranie. Usuń plik, jeśli chcesz pobrać ponownie.")
        return 0

    try:
        download_file(UCI_ZIP_URL, RAW_ZIP_PATH)
        csv_path = extract_csv(RAW_ZIP_PATH, RAW_DIR)
    except requests.RequestException as exc:
        print(f"Błąd sieci podczas pobierania: {exc}", file=sys.stderr)
        print(
            "Alternatywa: Mendeley Data — https://data.mendeley.com/datasets/shwpxscxy2/2",
            file=sys.stderr,
        )
        return 1

    # Ujednolicenie nazwy docelowej
    if csv_path.resolve() != RAW_CSV_PATH.resolve():
        csv_path.replace(RAW_CSV_PATH)

    size_mb = RAW_CSV_PATH.stat().st_size / (1024 * 1024)
    print(f"Gotowe: {RAW_CSV_PATH} ({size_mb:.1f} MB)")
    print("Następny krok: python prepare_data.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
