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
- After cleaning: **235,370** URLs; split **70/15/15**, seed **42**
- Full CSV is downloaded locally; it is not stored in this repository

```bash
python download_data.py
python prepare_data.py
```

## Technologies

- Python 3.12 (recommended)
- PyTorch (CUDA if available, otherwise CPU)
- pandas, NumPy, scikit-learn, Matplotlib, tqdm

## Architectures

| Model | Idea |
|-------|------|
| **CNN** | 1D convolutions over character embeddings — local URL patterns |
| **BiLSTM** | Bidirectional LSTM — sequential context in both directions |
| **CNN + BiLSTM** | CNN features fed into BiLSTM — local patterns + longer dependencies |

Shared setup: embedding dim 64, dropout 0.3, Adam lr `1e-3`, batch 256, `BCEWithLogitsLoss`, early stopping on validation F1, `max_len=200`.

## Project structure

```text
phishing-url-detection/
├── data/                  # README + samples; raw/processed ignored by git
├── models/                # cnn.py, bilstm.py, cnn_bilstm.py
├── src/                   # preprocessing, dataset, metrics, config
├── results/               # metrics, plots; *.pt checkpoints gitignored
├── report/                # notes for the university report / defense
├── download_data.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── compare_models.py
├── infer.py
├── download_model.py
├── requirements.txt
└── README.md
```

## Installation

```bash
py -3.12 -m venv .venv

# Windows
.\.venv\Scripts\activate

python -m pip install --upgrade pip
pip install -r requirements.txt
```

### GPU (NVIDIA CUDA)

```bash
pip uninstall torch -y
pip install torch --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Usage

```bash
python download_data.py
python prepare_data.py

python train.py --model cnn
python train.py --model bilstm
python train.py --model cnn_bilstm

python evaluate.py --model cnn
python evaluate.py --model bilstm
python evaluate.py --model cnn_bilstm

python compare_models.py

python infer.py --model cnn --url "https://example.com"
python download_model.py
```

## Results (test set)

Hardware: **NVIDIA GeForce RTX 3060 Laptop GPU**, PyTorch `2.6.0+cu124`.

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN | Train time | Params |
|-------|----------|-----------|--------|----|---------|----|----|------------|--------|
| CNN | 0.9981 | 0.9997 | 0.9959 | 0.9978 | 0.9990 | 4 | 62 | ~267 s | 103,361 |
| BiLSTM | 0.9982 | 0.9999 | 0.9958 | 0.9978 | 0.9990 | 2 | 63 | ~444 s | 70,977 |
| CNN+BiLSTM | 0.9982 | 0.9998 | 0.9959 | 0.9978 | 0.9990 | 3 | 62 | ~545 s | 333,505 |

Plots and JSON metrics: `results/*/`, comparison charts: `results/comparison/`.

### Short interpretation

- All three models reach nearly identical test quality on PhiUSIIL.
- **CNN** is the best practical trade-off: same F1/Recall, **shortest training time**.
- Hybrid does **not** clearly beat CNN/BiLSTM here; it is slower and larger.
- Recall for phishing is ~0.996 (about 62–63 missed phishing URLs on the test set).
- Very high scores may partly reflect dataset patterns / possible domain leakage; treat them cautiously for real-world claims.

## Limitations

- Only the URL string is analysed
- Dataset labels may become outdated as phishing tactics change
- Possible false positives / false negatives
- URL-level train/test split may allow domain leakage
- High in-dataset metrics do not prove production robustness

## License / data attribution

Code in this repository is for the university assignment. Dataset license: **CC BY 4.0** (see [`data/README.md`](data/README.md)).
