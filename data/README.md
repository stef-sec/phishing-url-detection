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
- `data/sample_output.csv` (example inference output, committed)

ZIP URL:

- `https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip`

## Columns used

| Column | Role |
|--------|------|
| `URL` | input string (character sequence) |
| `label` | class label |

All other PhiUSIIL feature columns are ignored.

## Label remapping

| PhiUSIIL original | Meaning | Project label |
|-------------------|---------|---------------|
| `1` | legitimate | `0` |
| `0` | phishing | `1` |

`project_label = 1 - original_label`

## Preprocessing (current)

1. Drop missing URL/label **before** string conversion (avoids `"nan"` strings)
2. `normalize_url`: strip + lowercase
3. Remove empty / literal `nan` URLs
4. Remap labels
5. Near-duplicate key: lowercase, drop `http(s)://`, drop leading `www.`, drop trailing `/`
6. Remove keys with conflicting labels (logged by `prepare_data.py`)
7. Deduplicate by near-duplicate key
8. Stratified split **70/15/15**, `seed=42`
9. Character vocabulary from **train only**
10. Encode + pad/truncate to `max_len=200`

## Current prepared sizes (after near-dedupe)

From a local `prepare_data.py` run:

| Check | Result |
|-------|--------|
| Raw rows | 235,795 |
| Conflicting near-duplicate keys removed | 43 keys (86 rows) |
| Clean rows | **231,747** |
| Legitimate (`0`) | 134,807 |
| Phishing (`1`) | 96,940 |
| Train | **162,222** |
| Val | **34,762** |
| Test | **34,763** |
| Vocab size (with pad/unk) | **61** |

Exact counts are also stored in `data/processed/meta.json` after you run `prepare_data.py`.

## Citation

```text
Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL Dataset.
UCI Machine Learning Repository. https://doi.org/10.24432/C5B30F
```
