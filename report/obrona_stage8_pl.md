# Stage 8 — Przygotowanie do obrony projektu

**Temat:** Wykrywanie stron phishingowych na podstawie adresów URL z wykorzystaniem głębokich sieci neuronowych  
**Projekt:** `phishing-url-detection`  
**Modele:** CNN, BiLSTM, CNN + BiLSTM (PyTorch)

Dokument jest przeznaczony do obrony: co mówi projekt, jakie komendy pokazać, czy trzeba ciągle trenować, oraz co robi każdy plik.

---

## 1. Co robi cały projekt (1 minuta na obronie)

Program klasyfikuje **adres URL** jako:

- `0` — legitimate (prawidłowy / legalny)
- `1` — phishing

Analizowana jest **tylko treść URL jako sekwencja znaków**.  
Program **nie otwiera strony**, nie sprawdza HTML, JavaScript ani certyfikatu.

Porównujemy trzy architektury w tych samych warunkach danych i treningu:

1. **CNN** — lokalne wzorce znaków  
2. **BiLSTM** — zależności sekwencyjne w obu kierunkach  
3. **CNN + BiLSTM** — najpierw lokalne cechy (CNN), potem kontekst (BiLSTM)

---

## 2. Czy trzeba ciągle uruchamiać `train.py`?

**Nie.**

| Sytuacja | Co robić |
|----------|----------|
| Pierwszy raz / odtwarzanie wyników | `train.py` dla każdego modelu |
| Pokaz u prowadzącego (demo) | **NIE trenować od zera** — użyć gotowych wag `results/*/best_model.pt` |
| Pokaz predykcji | `infer.py` |
| Pokaz metryk | `evaluate.py` lub gotowe JSON/wykresy |
| Porównanie modeli | `compare_models.py` |

**Na obronie wystarczy:**

1. aktywować venv  
2. pokazać `infer.py` na 1–2 URL  
3. pokazać metryki / wykresy w `results/`  
4. (opcjonalnie) krótko odpalić `evaluate.py` — **bez** pełnego treningu

Trening trwa kilka–kilkanaście minut na model (GPU). Nie ma sensu robić go „na żywo”, chyba że prowadzący wyraźnie poprosi o demonstrację procesu.

---

## 3. Co było w Twoim terminalu (analiza)

Na podstawie terminala projektu:

### Problem, który wystąpił
```text
python train.py --model cnn --epochs 3
ModuleNotFoundError: No module named 'torch'
```
**Przyczyna:** uruchomiono systemowy Python zamiast `.venv`.

### Poprawka
```powershell
.\.venv\Scripts\activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
Wynik: `2.6.0+cu124 True` — CUDA działa.

### Co potem uruchomiłeś
1. `python train.py --model cnn --epochs 3` — OK (CUDA, RTX 3060)  
2. `python evaluate.py --model cnn` — OK  
3. `python train.py --model bilstm --epochs 3` — OK  
4. `python evaluate.py --model bilstm` — OK  
5. `ls results\cnn` / `ls results\bilstm` — sprawdzenie artefaktów  
6. `python compare_models.py` — porównanie (uwaga: hybrid miał starsze pełne wyniki)  
7. `python infer.py --model cnn --url "https://www.siammongkol.com"` → Legitimate (P(phishing) = 0.0013; URL z `data/sample_urls.csv`)  
8. `python infer.py --model cnn --url "http://www.t8.wubmh.com"` → Phishing (P(phishing) = 1.0000; URL z `data/sample_urls.csv`)  
9. `git status --short` — kontrola plików przed commitem

### Wniosek do obrony
Potrafisz:
- uruchomić środowisko z CUDA,
- trenować i ewaluować modele,
- robić inferencję,
- porównać wyniki,
- nie wrzucać dużych danych/wag do gita bez kontroli.

---

## 4. Komendy do pokazu u prowadzącego (kolejność demo)

### A. Start środowiska (zawsze)
```powershell
cd <ścieżka-do-repo>/phishing-url-detection
.\.venv\Scripts\activate
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

### B. Dane (tylko jeśli brakuje `data/processed`)
```powershell
python download_data.py
python prepare_data.py
```
Jeśli `data/processed/` już istnieje — **nie trzeba** powtarzać.

### C. Demo bez treningu (zalecane na obronie)
```powershell
python download_model.py
python infer.py --model cnn --url "https://www.siammongkol.com"
python infer.py --model cnn --url "http://www.t8.wubmh.com"
python infer.py --model cnn --input data/sample_urls.csv --output data/sample_output.csv
python evaluate.py --model cnn
python compare_models.py
```

### D. Trening (tylko gdy trzeba odtworzyć wagi)
```powershell
python train.py --model cnn
python train.py --model bilstm
python train.py --model cnn_bilstm
```
Pełny trening (bez `--epochs`) używa domyślnych 10 epok + early stopping.

Szybki test procesu (nie „oficjalny” wynik):
```powershell
python train.py --model cnn --epochs 3
```

---

## 5. Co mówić prowadzącemu przy każdej komendzie

### `download_data.py`
„Pobieram publiczny zbiór PhiUSIIL z UCI. Nie trzymam pełnego CSV w repozytorium.”

### `prepare_data.py`
„Czyszczę dane, remapuję etykiety do konwencji 0=legit / 1=phishing, robię stratified split 70/15/15 z seed=42 i buduję słownik znaków tylko na train.”

### `train.py`
„Trenuję wybraną architekturę z BCEWithLogitsLoss i Adamem. Najlepszy model wybieram po val F1 i zapisuję do `best_model.pt`.”

### `evaluate.py`
„Liczą się metryki na niezależnym teście: accuracy, precision, recall, F1, ROC-AUC oraz macierz pomyłek. Dla phishingu szczególnie ważny jest recall (FN są niebezpieczne).”

### `compare_models.py`
„Porównuję trzy modele w tych samych warunkach: jakość, FP/FN i czas treningu.”

### `infer.py`
„To tryb użytkowy: podaję URL i dostaję predykcję oraz prawdopodobieństwo modelu. Confidence to nie gwarancja bezpieczeństwa strony.”

---

## 6. Co robi każdy ważny plik

### Skrypty główne

| Plik | Rola |
|------|------|
| `download_data.py` | Pobiera ZIP PhiUSIIL z UCI do `data/raw/` |
| `prepare_data.py` | Uruchamia preprocessing i zapisuje split + vocab |
| `train.py` | Trenuje model (`cnn` / `bilstm` / `cnn_bilstm`) |
| `evaluate.py` | Ewaluacja na teście + wykresy |
| `compare_models.py` | Tabela i wykresy porównawcze |
| `infer.py` | Predykcja dla jednego URL |
| `download_model.py` | Sprawdza lokalne wagi / instrukcja ich uzyskania |
| `requirements.txt` | Lista zależności środowiska |
| `README.md` | Dokumentacja projektu (EN) |
| `.gitignore` | Ignoruje `.venv`, surowe dane, `*.pt` |

### Modele (`models/`)

| Plik | Rola |
|------|------|
| `models/cnn.py` | Klasyfikator 1D CNN |
| `models/bilstm.py` | Klasyfikator BiLSTM (`pack_padded_sequence`) |
| `models/cnn_bilstm.py` | Hybryda CNN → BiLSTM |
| `models/__init__.py` | Fabryka `build_model(...)` |

### Logika wspólna (`src/`)

| Plik | Rola |
|------|------|
| `src/config.py` | Seed, ścieżki, hiperparametry |
| `src/preprocessing.py` | Czyszczenie, split, vocab, encode URL |
| `src/dataset.py` | PyTorch `Dataset` / `DataLoader` |
| `src/metrics.py` | Metryki i wykresy (CM, ROC, loss) |

### Dane (`data/`)

| Plik / folder | Rola |
|---------------|------|
| `data/README.md` | Źródło, licencja, audit zbioru |
| `data/sample_urls.csv` | Mały przykład wejścia (Moodle) |
| `data/sample_infer_output.txt` | Przykład wyjścia `infer.py --url` (2 URL z `sample_urls.csv`) |
| `data/sample_output.csv` | Wynik `infer.py --input data/sample_urls.csv` |
| `analysis/dataset_bias.py` | Analiza biasu zbioru (końcowy `/`, `http://`) |
| `data/raw/` | Pełny CSV (lokalnie, nie do gita) |
| `data/processed/` | train/val/test + vocab (lokalnie) |

### Wyniki (`results/`)

| Plik | Rola |
|------|------|
| `best_model.pt` | Wagi najlepszego modelu |
| `train_info.json` | Czas, device, parametry |
| `history.json` | Przebieg loss/F1 |
| `test_metrics.json` | Metryki testowe |
| `confusion_matrix.png` | Macierz pomyłek |
| `roc_curve.png` | Krzywa ROC |
| `loss_curves.png` | Krzywe uczenia |
| `results/comparison/` | Porównanie trzech modeli |

### Raport (`report/`)

| Plik | Rola |
|------|------|
| `obrona_stage8_pl.md` | Ten dokument — obrona |
| `sprawozdanie_pl.md` | Sprawozdanie (pełny opis algorytmu, wyniki, ograniczenia) |
| `defense_notes_ru.md` | Krótka ściąga po rosyjsku |

---

## 7. Pipeline danych (do wyjaśnienia)

```text
URL (tekst)
  -> znaki
  -> indeksy ze słownika (vocab)
  -> padding/truncation do długości 200
  -> Embedding
  -> CNN / BiLSTM / Hybrid
  -> logit
  -> sigmoid => P(phishing)
  -> próg 0.5 => klasa 0/1
```

**Dlaczego vocab tylko z train?**  
Żeby nie było wycieku informacji z val/test do słownika (data leakage).

**Remap etykiet PhiUSIIL:**  
oryginał: `1=legitimate`, `0=phishing`  
w projekcie: `0=legitimate`, `1=phishing`  
wzór: `project_label = 1 - original_label`

---

## 8. Jak działają modele (wersja na pytania)

### CNN
- Embedding zamienia indeks znaku na wektor.
- Conv1d z oknami 3/4/5 szuka lokalnych n-gramów znaków.
- ReLU + max-pooling wybiera najsilniejsze aktywacje.
- Warstwa liniowa daje logit klasy phishing.

### BiLSTM
- Embedding jak wyżej.
- LSTM czyta sekwencję do przodu i do tyłu.
- `pack_padded_sequence` ignoruje padding.
- Łączymy stany końcowe obu kierunków i klasyfikujemy.

### CNN + BiLSTM
- CNN najpierw wyciąga lokalne cechy.
- BiLSTM modeluje zależności między tymi cechami wzdłuż URL.
- Na końcu klasyfikator liniowy.

### Loss i optymalizacja
- `BCEWithLogitsLoss` — stabilna binarna entropia krzyżowa (logit + sigmoid wewnątrz).
- Adam, `lr=1e-3`.
- Early stopping na **val F1**.

---

## 9. Metryki — co powiedzieć

- **Accuracy** — odsetek wszystkich poprawnych predykcji.
- **Precision** — spośród przewidzianych jako phishing, ile naprawdę jest phishingiem.
- **Recall** — spośród prawdziwych phishingów, ile wykryliśmy (**kluczowe**; FN = przeoczony atak).
- **F1** — kompromis precision/recall.
- **ROC-AUC** — jakość rankingowania według prawdopodobieństwa.
- **FP** — fałszywy alarm (legalny URL uznany za phishing).
- **FN** — przeoczenie phishingu (najbardziej niebezpieczne praktycznie).

---

## 10. Wyniki — jak je interpretować na obronie

Aktualne wyniki testowe (po `run_all.ps1`, źródło: `results/comparison_table.md`):

| Model | Acc | Recall | F1 | FN | Czas |
|-------|-----|--------|----|----|------|
| CNN | 0.9990 | 0.9976 | 0.9988 | 35 | ~101 s |
| BiLSTM | 0.9991 | 0.9978 | 0.9989 | 32 | ~428 s |
| CNN+BiLSTM | 0.9991 | 0.9980 | 0.9990 | 29 | ~558 s |
| Baseline | 0.9976 | 0.9944 | 0.9972 | 82 | ~18 s |

To można powiedzieć tak:

> „Na tym zbiorze wszystkie trzy modele neuronowe osiągają podobną jakość.  
> Najlepszy recall ma hybryda (FN=29), ale CNN jest najlepszym kompromisem praktycznym, bo uczy się najszybciej.  
> Hybryda daje tylko niewielką poprawę, a jest wolniejsza i większa.  
> Baseline TF-IDF jest mocny, lecz słabszy w recall.  
> Wysokie metryki trzeba interpretować ostrożnie: zbiór ma skróty (końcowy `/` i `http://` zawsze oznaczają phishing), możliwy jest domain leakage, a detekcja tylko po URL nie gwarantuje bezpieczeństwa strony.”

Epoki: CNN wykonał 4 epoki, ale zapisany checkpoint pochodzi z 1. epoki (najlepszy val F1); BiLSTM 10 epok (checkpoint z 9.), hybryda 9 epok (checkpoint z 6.). Baseline nie ma epok („-”), a jego 100 001 parametrów to 100 000 wag regresji logistycznej + bias.

---

## 11. Ograniczenia systemu (obowiązkowo)

1. Analiza wyłącznie stringa URL.  
2. Predykcja „Legitimate” ≠ strona jest bezpieczna.  
3. Zbiór może się starzeć (nowe techniki phishingu).  
4. Możliwe FP/FN.  
5. Split na poziomie URL może umieszczać podobne domeny w train i test.  
6. Bias zbioru: wszystkie URL-e zakończone `/` (34 725) i wszystkie z `http://` (49 929) są phishingiem (`analysis/dataset_bias.py`) — modele uczą się tych skrótów.

### Pytanie: „Dlaczego `https://www.wikipedia.org/` jest klasyfikowany jako phishing?”

> „To efekt biasu zbioru PhiUSIIL, czyli shortcut learning. Po czyszczeniu każdy URL kończący się na `/` (34 725 adresów) ma etykietę phishing, a żaden legalny URL w zbiorze nie kończy się ukośnikiem. Modele nauczyły się, że `/` na końcu oznacza phishing.  
> Rzeczywiste wyniki `infer.py`: dla `https://www.wikipedia.org/` P(phishing) = 0,7481 (CNN), 0,9899 (BiLSTM), 0,9979 (hybryda), a dla `https://www.wikipedia.org` bez ukośnika tylko 0,0004 / 0,0002 / 0,0002.  
> Podobnie każdy URL z `http://` w zbiorze jest phishingiem. Dlatego ~99,9% na teście to wynik na rozkładzie PhiUSIIL, a nie gwarancja generalizacji. Poprawka: normalizacja końcowego `/` i schematu przed treningiem albo test na innym zbiorze.”

---

## 12. Mini-scenariusz obrony (5–7 minut)

1. **Cel projektu** (30 s)  
2. **Dane PhiUSIIL + preprocessing** (1 min)  
3. **Trzy architektury i dlaczego** (1–2 min)  
4. **Demo:** `infer.py` na 2 URL (1 min)  
5. **Wyniki + porównanie** (1–2 min)  
6. **Ograniczenia i wnioski** (1 min)

---

## 13. Checklist przed obroną

- [ ] Działa `.venv` i `import torch` (najlepiej CUDA True)  
- [ ] Istnieją `results/cnn/best_model.pt` (oraz ideally pozostałe modele)  
- [ ] Działa `infer.py`  
- [ ] Masz otwarte wykresy: confusion matrix / comparison  
- [ ] Potrafisz wyjaśnić remap etykiet i `max_len=200`  
- [ ] Potrafisz powiedzieć, czemu **nie** trzeba trenować na żywo  
- [ ] Masz gotową odpowiedź o ograniczeniach URL-only

---

## 14. Najważniejsze komendy „ściąga”

```powershell
.\.venv\Scripts\activate
python infer.py --model cnn --url "https://www.siammongkol.com"
python infer.py --model cnn --url "http://www.t8.wubmh.com"
python analysis/dataset_bias.py
python evaluate.py --model cnn
python compare_models.py
```

Trening tylko gdy trzeba odtworzyć wagi:

```powershell
python train.py --model cnn
python train.py --model bilstm
python train.py --model cnn_bilstm
```
