# Phishing URL Detection Using Deep Learning

Binary classification of URLs as **legitimate** (`0`) or **phishing** (`1`) using character-level deep learning.

University course project (*Uczenie maszynowe*): compare **CNN**, **BiLSTM**, and **CNN + BiLSTM** under the same data and training conditions, plus a classical TF-IDF baseline.

**Polish title:** Wykrywanie stron phishingowych na podstawie adresów URL z wykorzystaniem głębokich sieci neuronowych.

## Objectives

- Train and compare CNN, BiLSTM, and CNN+BiLSTM on URL strings
- Evaluate with Accuracy, Precision, Recall, F1-score, and ROC-AUC
- Provide reproducible scripts for data download, training, evaluation, and inference

## Cybersecurity motivation

Phishing often relies on deceptive links. A URL-only classifier is a fast research prototype, but it does **not** inspect page content, JavaScript, certificates, or hosting behaviour. A “legitimate” prediction is **not** a safety guarantee.

## Dataset

- **PhiUSIIL Phishing URL Dataset** (UCI ML Repository, CC BY 4.0)
- Details: [`data/README.md`](data/README.md)
- After cleaning / near-dedupe: **231,747** URLs → split **162,222 / 34,762 / 34,763** (train/val/test), seed **42**
- Full CSV is downloaded locally and is gitignored

```bash
python download_data.py
python prepare_data.py
```

URLs are lowercased and near-duplicates (scheme / `www` / trailing slash) are removed before the stratified split.

## Technologies

- Python **3.12**
- PyTorch **2.6.0** (CUDA or CPU)
- pandas, NumPy, scikit-learn, Matplotlib, tqdm

## Architectures

| Model | Idea |
|-------|------|
| **CNN** | 1D convolutions over character embeddings (pad-masked pooling) |
| **BiLSTM** | Bidirectional LSTM with `pack_padded_sequence` |
| **CNN + BiLSTM** | CNN features fed into BiLSTM |
| **Baseline** | Character TF-IDF (3–5 grams) + Logistic Regression |

Shared neural setup: embedding 64, dropout 0.3, Adam `1e-3`, batch 256, `BCEWithLogitsLoss`, early stopping on val F1, `max_len=200`.

## Project structure

```text
phishing-url-detection/
├── data/                 # README + samples; raw/processed gitignored
├── models/               # cnn.py, bilstm.py, cnn_bilstm.py
├── src/                  # preprocessing, dataset, metrics, config
├── results/              # metrics/plots; *.pt gitignored
├── report/               # sprawozdanie_pl.md (report), defense notes
├── analysis/             # dataset_bias.py (URL-format shortcuts)
├── download_data.py
├── prepare_data.py
├── train.py
├── evaluate.py
├── baseline.py
├── compare_models.py
├── infer.py
├── download_model.py
├── pack_models.ps1       # zip local weights for a GitHub Release
├── run_all.ps1 / run_all.sh
├── requirements.txt
└── README.md
```

## Installation

### Windows

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Linux / macOS

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### PyTorch: CUDA (NVIDIA)

```bash
pip uninstall torch -y
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### PyTorch: CPU only

```bash
pip uninstall torch -y
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## Download pretrained weights

Weights (`.pt`) are not stored in git. They are published as `pretrained_models.zip` in
[GitHub Release v1.0](https://github.com/stef-sec/phishing-url-detection/releases/tag/v1.0).

```bash
python download_model.py                 # downloads weights from Release v1.0
python download_model.py --keep-archive  # same, but keeps results/_download/pretrained_models.zip
```

`download_model.py` extracts `results/<model>/best_model.pt` for all three models and deletes the
downloaded ZIP afterwards (unless `--keep-archive`). Archive layout:

```text
cnn/best_model.pt
bilstm/best_model.pt
cnn_bilstm/best_model.pt
```

Maintainers: `.\pack_models.ps1` builds this ZIP from local checkpoints for a new release.

Checkpoints are loaded with `torch.load(weights_only=True)`. If loading fails, `evaluate.py` / `infer.py`
print the file path and exit with code 1 (re-download or retrain). `--allow-unsafe-load` enables
`weights_only=False` and should be used only for a trusted legacy checkpoint.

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
python baseline.py
python compare_models.py

python infer.py --model cnn --url "https://example.com"
python infer.py --model cnn --input data/sample_urls.csv --output data/sample_output.csv
```

### One-shot fair comparison (recommended)

Windows:

```powershell
.\run_all.ps1
```

Linux/macOS:

```bash
bash run_all.sh
```

## Results

Hardware: **NVIDIA GeForce RTX 3060 Laptop GPU**, PyTorch `2.6.0+cu124`.  
Source of truth: [`results/comparison_table.md`](results/comparison_table.md) (generated from `results/*/test_metrics.json`).

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN | Train time (s) | Params | Epochs |
|-------|----------|-----------|--------|----|---------|----|----|----------------|--------|--------|
| cnn | 0.9990 | 1.0000 | 0.9976 | 0.9988 | 0.9993 | 0 | 35 | 100.8 | 102,977 | 4 |
| bilstm | 0.9991 | 1.0000 | 0.9978 | 0.9989 | 0.9995 | 0 | 32 | 428.1 | 70,593 | 10 |
| cnn_bilstm | 0.9991 | 0.9999 | 0.9980 | 0.9990 | 0.9995 | 1 | 29 | 558.3 | 333,121 | 9 |
| baseline | 0.9976 | 1.0000 | 0.9944 | 0.9972 | 0.9991 | 0 | 82 | 18.2 | 100,001 | - |

- **Epochs** = number of epochs actually run (early stopping on val F1, patience 3), not the epoch of the saved checkpoint. Best-val-F1 checkpoint epoch: cnn: 1, bilstm: 9, cnn_bilstm: 6.
- **Params** for `baseline` = weights of the logistic regression (one per TF-IDF feature) + 1 bias; Epochs `-` because the model is fitted by the solver, not trained in epochs.

### Short interpretation

- All neural models are very close on this dataset.
- **cnn_bilstm** has the best phishing recall (FN = 29).
- **CNN** is the best speed/quality trade-off (~101 s vs ~558 s for the hybrid).
- Hybrid helps only slightly vs CNN/BiLSTM; it is larger and slower.
- TF-IDF baseline is strong but weaker on recall (FN = 82).
- High scores partly reflect dataset shortcuts (trailing `/`, `http://`), see [Dataset bias](#dataset-bias--shortcut-learning).

Full report (Polish): [`report/sprawozdanie_pl.md`](report/sprawozdanie_pl.md).

Plots: `results/*/confusion_matrix.png`, `results/comparison/`.

## Inference notes

- Input URLs are lowercased before encoding (`normalize_url`).
- Uppercase URLs (e.g. `HTTPS://WWW.PYTHON.ORG`) are handled the same as lowercase.
- Confidence is printed with two decimals.
- Confidence is the model probability, not a safety guarantee.

## Limitations

- Only the URL string is analysed
- Labels may become outdated as phishing tactics change
- Possible false positives / false negatives
- Near-duplicate removal reduces but does not eliminate all domain leakage
- High in-dataset scores do not prove production robustness

### Dataset bias / shortcut learning

In the cleaned PhiUSIIL data (train + val + test, 231,747 URLs) two surface features fully determine the label
(computed by `python analysis/dataset_bias.py`):

| Group | URLs | Phishing | Phishing share |
|-------|------|----------|----------------|
| ends with `/` | 34,725 | 34,725 | 100.00% |
| does not end with `/` | 197,022 | 62,215 | 31.58% |
| scheme `http://` | 49,929 | 49,929 | 100.00% |
| scheme `https://` | 181,818 | 47,011 | 25.86% |

The models learn these shortcuts. Real `infer.py` runs on the same site:

| URL | cnn P(phishing) | bilstm P(phishing) | cnn_bilstm P(phishing) |
|-----|-----------------|--------------------|------------------------|
| `https://www.wikipedia.org/` | 0.7481 → Phishing | 0.9899 → Phishing | 0.9979 → Phishing |
| `https://www.wikipedia.org` | 0.0004 → Legitimate | 0.0002 → Legitimate | 0.0002 → Legitimate |

A single trailing slash flips the decision for a well-known legitimate site, so part of the ~99.9% test score
reflects dataset artefacts rather than a general notion of phishing. Any `http://` URL is similarly pushed
towards phishing. Results should be read as in-distribution performance on PhiUSIIL only.

## License / data attribution

Code in this repository is for the university assignment. Dataset license: **CC BY 4.0** (see [`data/README.md`](data/README.md)).
