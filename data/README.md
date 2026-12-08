# Dataset: PhiUSIIL Phishing URL Dataset

## Source

- **Name:** PhiUSIIL Phishing URL (Website) Dataset
- **Repository:** [UCI Machine Learning Repository — Dataset 967](https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset)
- **Paper:** Prasad, A., & Chandra, S. (2024). *PhiUSIIL: A diverse security profile empowered phishing URL detection framework based on similarity index and incremental learning.* Computers & Security.  
  DOI: [10.1016/j.cose.2023.103545](https://doi.org/10.1016/j.cose.2023.103545)
- **License:** [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **Mirror (same data):** [Mendeley Data](https://data.mendeley.com/datasets/shwpxscxy2/2)

## Download

Do **not** commit the full CSV to GitHub/Moodle.

```bash
python download_data.py
python prepare_data.py
```

Expected local files:

- `data/raw/PhiUSIIL_Phishing_URL_Dataset.csv` (~54 MB, gitignored)
- `data/processed/train.csv`, `val.csv`, `test.csv` (gitignored)
- `data/processed/vocab.json`, `meta.json` (gitignored)
- `data/sample_urls.csv` (small Moodle example, committed)

ZIP URL used by the project:

- `https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip`

## What we use from this dataset

The CSV has **56 columns** (URL + many engineered webpage/URL features + label).

For this project we use **only**:

| Column | Role |
|--------|------|
| `URL` | input string (character sequence) |
| `label` | class label |

All other feature columns (`URLLength`, `IsHTTPS`, HTML-related fields, etc.) are **ignored**, because the models classify the URL string itself, not handcrafted features.

## Original labels vs project labels

| PhiUSIIL original | Meaning | Project label |
|-------------------|---------|---------------|
| `1` | legitimate | `0` |
| `0` | phishing | `1` |

Remap rule: `project_label = 1 - original_label`.

## Stage 1 audit summary (local check)

Checked on the official UCI CSV:

| Check | Result |
|-------|--------|
| Rows | 235,795 |
| Missing URL / label | 0 |
| Empty URL strings | 0 |
| Original class counts | legitimate (`1`): 134,850 · phishing (`0`): 100,945 |
| Exact duplicate URLs | 425 |
| Unique URLs | 235,370 |
| Conflicting labels for same URL | 0 |
| After exact URL dedupe | 235,370 rows (phishing 100,520 · legitimate 134,850) |

### URL length distribution

| Stat | Value |
|------|-------|
| min | 14 |
| median (50%) | 28 |
| 90% | 50 |
| 95% | 74 |
| 99% | 144 |
| max | 6097 |
| URLs longer than 200 | 1,427 (~0.6%) |

**Recommended `max_len` for character sequences:** `200`  
(covers ~99.4% of URLs; longer URLs are truncated)

### Domains (approximate)

- ~220k unique domains
- Some domains repeat often (e.g. `ipfs.io`, `docs.google.com`)
- **Limitation:** a random URL-level split may put similar domains into both train and test (domain leakage). For this course project we use a stratified URL split and discuss this limitation in the report.

## Preprocessing (implemented)

Implemented in `src/preprocessing.py` / `prepare_data.py`:

1. Load CSV, keep `URL` + `label`
2. Drop missing/empty/invalid rows
3. Drop exact duplicate URLs
4. Remap labels to `0=legitimate`, `1=phishing`
5. Analyze class balance
6. Stratified split **70% / 15% / 15%**, `random_seed=42`
7. Build character vocabulary from the **training** split only
8. Encode characters → integers, pad/truncate to `max_len=200` (in `UrlDataset`)

## Citation

```text
Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL Dataset.
UCI Machine Learning Repository. https://doi.org/10.24432/C5B30F
```

Also cite the paper DOI above in the university report.
