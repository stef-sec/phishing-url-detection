# Phishing URL Detection Using Deep Learning

Binary classification of URLs as **legitimate** (`0`) or **phishing** (`1`) using character-level deep learning.

University course project (*Uczenie maszynowe*): compare three neural architectures under the same data and training conditions.

**Polish title:** Wykrywanie stron phishingowych na podstawie adresów URL z wykorzystaniem głębokich sieci neuronowych.

## Objectives

- Train and compare **CNN**, **BiLSTM**, and **CNN + BiLSTM** on URL strings
- Evaluate with Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Provide reproducible scripts for data download, training, evaluation, and inference

## Cybersecurity motivation

Phishing often relies on deceptive links that lead users to fraudulent sites. A URL-only classifier can act as a fast research prototype for threat detection, but it does **not** inspect page content, JavaScript, certificates, or hosting behaviour. A “legitimate” prediction is **not** a safety guarantee.

## Dataset

- **PhiUSIIL Phishing URL Dataset** (UCI ML Repository, CC BY 4.0)
- Details, citation, and audit notes: [`data/README.md`](data/README.md)
- Full CSV is downloaded locally; it is not stored in this repository

```bash
python download_data.py
python prepare_data.py
```

This downloads PhiUSIIL into `data/raw/` (gitignored) and writes train/val/test splits plus `vocab.json` into `data/processed/`.

## Technologies

- Python 3.12 (recommended)
- PyTorch (CUDA if available, otherwise CPU)
- pandas, NumPy, scikit-learn, Matplotlib, tqdm

## Architectures (planned)

| Model | Idea |
|-------|------|
| **CNN** | 1D convolutions over character embeddings — local URL patterns |
| **BiLSTM** | Bidirectional LSTM — sequential context in both directions |
| **CNN + BiLSTM** | CNN features fed into BiLSTM — local patterns + longer dependencies |

All models share the same preprocessing, split (`70/15/15`, seed `42`), and evaluation protocol.

## Project structure

```text
phishing-url-detection/
├── data/                  # README + sample; raw/processed ignored by git
├── models/                # cnn.py, bilstm.py, cnn_bilstm.py (next stages)
├── src/                   # preprocessing, dataset, metrics, config
├── results/               # per-model metrics, plots, checkpoints
├── report/                # university report drafts
├── download_data.py       # download PhiUSIIL from UCI
├── prepare_data.py        # clean, split, build character vocab
├── train.py               # Stage 4
├── evaluate.py            # Stage 4–5
├── infer.py               # Stage 6
├── download_model.py      # Stage 7
├── requirements.txt
└── README.md
```

## Installation

```bash
# Prefer Python 3.12 (this project uses 3.12 in .venv)
py -3.12 -m venv .venv

# Windows
.\.venv\Scripts\activate

# macOS / Linux
# source .venv/bin/activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### GPU (NVIDIA CUDA) — recommended on RTX 3060

Default `pip install torch` may install a **CPU-only** build. For CUDA:

```bash
pip install --upgrade torch --index-url https://download.pytorch.org/whl/cu124
```

Check:

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

CPU-only execution remains supported if CUDA is unavailable.

## Usage

### Data preparation (Stage 3)

```bash
python download_data.py
python prepare_data.py
```

### Training / evaluation / inference (later stages)

```bash
python train.py --model cnn
python train.py --model bilstm
python train.py --model cnn_bilstm
python evaluate.py --model cnn
python infer.py --model cnn --url "https://example.com"
```

## Results

Results will be added **after** the three models are trained. No metrics are invented in advance.

## Limitations

- Only the URL string is analysed
- Dataset labels may become outdated as phishing tactics change
- Possible false positives / false negatives
- URL-level train/test split may allow domain leakage (discussed in the report)

## License / data attribution

Code in this repository is for the university assignment. Dataset license: **CC BY 4.0** (see [`data/README.md`](data/README.md)).
