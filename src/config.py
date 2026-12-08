"""Wspólna konfiguracja projektu (ścieżki, seed, hiperparametry danych)."""

from pathlib import Path

# Katalog główny repozytorium (rodzic folderu src/)
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Ścieżki danych
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
RESULTS_DIR = PROJECT_ROOT / "results"

RAW_CSV_NAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
RAW_CSV_PATH = RAW_DIR / RAW_CSV_NAME
RAW_ZIP_PATH = RAW_DIR / "phiusiil.zip"

# Oficjalne źródło UCI (CC BY 4.0)
UCI_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/"
    "phiusiil+phishing+url+dataset.zip"
)

# Reprodukowalność — ten sam seed dla wszystkich modeli
RANDOM_SEED = 42

# Podział zbioru: 70% train / 15% val / 15% test
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# Stała długość sekwencji znaków URL (Stage 1: ~99.4% URL <= 200)
MAX_LEN = 200

# Specjalne tokeny w słowniku znaków
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
PAD_IDX = 0
UNK_IDX = 1

# Pliki artefaktów po preprocessingu
TRAIN_CSV = PROCESSED_DIR / "train.csv"
VAL_CSV = PROCESSED_DIR / "val.csv"
TEST_CSV = PROCESSED_DIR / "test.csv"
VOCAB_PATH = PROCESSED_DIR / "vocab.json"
META_PATH = PROCESSED_DIR / "meta.json"

# Domyślne parametry DataLoader (używane później w train.py)
BATCH_SIZE = 256
NUM_WORKERS = 0  # na Windows bezpieczniej 0
