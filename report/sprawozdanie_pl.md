# Sprawozdanie — Wykrywanie phishingowych URL (CNN / BiLSTM / Hybrid)

Liczby poniżej pochodzą z `data/processed/meta.json`, `results/*/test_metrics.json`,
`results/*/train_info.json` i `results/comparison_table.md` (po uruchomieniu `run_all.ps1`)
oraz ze skryptu `analysis/dataset_bias.py`.

---

## 1. Opis projektu

Celem projektu jest zbudowanie systemu uczenia maszynowego, który na podstawie **samego adresu URL** (ciągu znaków) przewiduje, czy adres jest:

- `0` — legitimate (legalny),
- `1` — phishing.

Porównano trzy architektury głębokich sieci neuronowych w **identycznych** warunkach danych i treningu:

1. CNN (1D),
2. BiLSTM,
3. CNN + BiLSTM (hybryda),

oraz klasyczny baseline: TF-IDF na znakowych n-gramach + regresja logistyczna.

Kontekst: cybersecurity / threat detection. System jest prototypem badawczym — **nie** analizuje HTML, JS, certyfikatów ani zachowania strony.

---

## 2. Opis problemu (formalnie)

Niech \(\Sigma\) będzie alfabetem znaków występujących w URL (po normalizacji).  
W projekcie \(|\Sigma| = 61\) (łącznie z tokenami specjalnymi `<pad>`, `<unk>` w implementacji indeksowania).

URL reprezentujemy jako sekwencję znaków:
\[
x = (c_1, c_2, \ldots, c_L), \quad c_i \in \Sigma,\quad L \le 200.
\]
Dłuższe URL są obcinane, krótsze dopełniane paddingiem do długości \(200\).

Etykieta binarna:
\[
y \in \{0,1\},
\]
gdzie \(y=1\) oznacza phishing.

Model zwraca logit \(z \in \mathbb{R}\). Prawdopodobieństwo phishingu:
\[
p = \sigma(z) = \frac{1}{1+e^{-z}}.
\]
Reguła decyzji z progiem \(\tau = 0.5\):
\[
\hat{y} = \mathbf{1}[p \ge \tau].
\]

Jest to **klasyfikacja binarna** sekwencji znaków.

---

## 3. Dane wejściowe i wyjściowe

### Źródło
- Zbiór **PhiUSIIL** (UCI ML Repository, dataset 967), licencja **CC BY 4.0**.
- Artykuł: Prasad & Chandra, *Computers & Security*, 2024.

### Wejście / wyjście
- Wejście: string URL.
- Wyjście treningowe: etykieta \(y\).
- Wyjście inference: klasa + \(p=\sigma(z)\).

### Przekodowanie etykiet
W PhiUSIIL: `1=legitimate`, `0=phishing`.  
W projekcie:
\[
y = 1 - y_{\text{orig}}.
\]

### Przygotowanie
1. Usunięcie braków **przed** konwersją do stringa.
2. `normalize_url`: lowercase + trim.
3. Klucz near-duplicate: bez schematu `http(s)://`, bez `www.`, bez `/` na końcu.
4. Usunięcie konfliktów etykiet dla tego samego klucza (43 klucze / 86 wierszy).
5. Deduplikacja po kluczu.
6. Stratified split 70/15/15, `seed=42`.
7. Słownik znaków **tylko z train**.

### Rozmiary (z `meta.json`)
- raw: **235795**
- clean: **231747** (legit 134807, phishing 96940)
- train / val / test: **162222 / 34762 / 34763**

Reprodukcja:
```bash
python download_data.py
python prepare_data.py
```

---

## 4. Opis algorytmu

### 4.1 Embedding
Każdy indeks znaku \(c_i\) mapujemy na wektor:
\[
\mathbf{e}_i = E[c_i] \in \mathbb{R}^{d},\quad d=64.
\]
Indeks paddingu ma wektor zerowy (`padding_idx`).

### 4.2 CNN (1D)
Dla jądra o szerokości \(k\) i filtrze \(w\):
\[
h_t = \mathrm{ReLU}\Big(\sum_{j=0}^{k-1} \langle w_j, \mathbf{e}_{t+j} \rangle + b\Big).
\]
Stosujemy równolegle jądra \(k \in \{3,4,5\}\).  
Przed globalnym max-poolingiem pozycje odpowiadające oknom poza prawdziwą długością URL są maskowane wartością \(-\infty\) (padding nie wpływa na max).  
Połączenie cech z filtrów + warstwa liniowa → logit \(z\).

Schemat (B — rozmiar batcha, L = 200, wymiary jak w `models/cnn.py`):

```text
x: (B, 200)  indeksy znaków
  └─ Embedding(61, 64, padding_idx=0)     → (B, 200, 64)
  └─ transpose                            → (B, 64, 200)
      ├─ Conv1d(64→128, k=3) + ReLU       → (B, 128, 198) ─ maska pad → max po czasie → (B, 128)
      ├─ Conv1d(64→128, k=4) + ReLU       → (B, 128, 197) ─ maska pad → max po czasie → (B, 128)
      └─ Conv1d(64→128, k=5) + ReLU       → (B, 128, 196) ─ maska pad → max po czasie → (B, 128)
  └─ concat                               → (B, 384)
  └─ Dropout(0.3)                         → (B, 384)
  └─ Linear(384 → 1)                      → (B, 1) → squeeze → logit z: (B,)
```

Długość wyjścia splotu bez paddingu: \(L_{out} = L - k + 1\).

Wyprowadzenie liczby parametrów. Embedding: \(|\Sigma| \cdot d\). Conv1d: \(C_{in} \cdot C_{out} \cdot k + C_{out}\) (wagi + bias). Linear: \(n_{in} \cdot n_{out} + n_{out}\).

| Warstwa | Wzór | Parametry |
|---------|------|-----------|
| Embedding(61, 64) | \(61 \cdot 64\) | 3 904 |
| Conv1d k=3 | \(64 \cdot 128 \cdot 3 + 128\) | 24 704 |
| Conv1d k=4 | \(64 \cdot 128 \cdot 4 + 128\) | 32 896 |
| Conv1d k=5 | \(64 \cdot 128 \cdot 5 + 128\) | 41 088 |
| Linear(384, 1) | \(384 \cdot 1 + 1\) | 385 |
| **Razem** | | **102 977** |

Suma zgadza się z `sum(p.numel() for p in model.parameters())` oraz z `results/cnn/train_info.json` (`trainable_params = 102977`).

### 4.3 LSTM / BiLSTM
Komórka LSTM (uproszczony zapis bramek):
\[
\begin{aligned}
i_t &= \sigma(W_i x_t + U_i h_{t-1} + b_i),\\
f_t &= \sigma(W_f x_t + U_f h_{t-1} + b_f),\\
o_t &= \sigma(W_o x_t + U_o h_{t-1} + b_o),\\
\tilde{c}_t &= \tanh(W_c x_t + U_c h_{t-1} + b_c),\\
c_t &= f_t \odot c_{t-1} + i_t \odot \tilde{c}_t,\\
h_t &= o_t \odot \tanh(c_t).
\end{aligned}
\]
BiLSTM liczy kierunek w przód i wstecz; wektor końcowy to konkatenacja stanów.  
`pack_padded_sequence` pomija padding w aktualizacji RNN.

Schemat (`models/bilstm.py`):

```text
x: (B, 200)
  └─ Embedding(61, 64, padding_idx=0)            → (B, 200, 64)
  └─ pack_padded_sequence(długości bez paddingu)
  └─ BiLSTM(64 → 64 w każdym kierunku, 1 warstwa)
       h_n: (2, B, 64)   [stan końcowy: w przód, wstecz]
  └─ concat(h_n[0], h_n[1])                      → (B, 128)
  └─ Dropout(0.3)                                → (B, 128)
  └─ Linear(128 → 1)                             → logit z: (B,)
```

Parametry LSTM dla jednego kierunku (4 bramki: \(i, f, \tilde{c}, o\); PyTorch ma dwa wektory bias \(b_{ih}, b_{hh}\)):
\[
4\,(d_{in} \cdot h + h \cdot h + h + h).
\]

| Warstwa | Wzór | Parametry |
|---------|------|-----------|
| Embedding(61, 64) | \(61 \cdot 64\) | 3 904 |
| LSTM w przód (\(d_{in}=64, h=64\)) | \(4(64\cdot64 + 64\cdot64 + 64 + 64)\) | 33 280 |
| LSTM wstecz | jw. | 33 280 |
| Linear(128, 1) | \(128 + 1\) | 129 |
| **Razem** | | **70 593** |

Zgodne z `results/bilstm/train_info.json` (`trainable_params = 70593`).

### 4.4 Hybryda CNN + BiLSTM
1. Embedding,
2. równoległe Conv1d (z paddingiem zachowującym długość; wyrównanie przez `adaptive_avg_pool1d` gdy trzeba),
3. BiLSTM na sekwencji cech CNN,
4. warstwa liniowa → logit.

Schemat (`models/cnn_bilstm.py`, Conv1d z `padding = k // 2`):

```text
x: (B, 200)
  └─ Embedding(61, 64, padding_idx=0)               → (B, 200, 64)
  └─ transpose                                      → (B, 64, 200)
      ├─ Conv1d(64→128, k=3, pad=1) + ReLU          → (B, 128, 200)
      ├─ Conv1d(64→128, k=4, pad=2) + ReLU          → (B, 128, 201) → adaptive_avg_pool1d → (B, 128, 200)
      └─ Conv1d(64→128, k=5, pad=2) + ReLU          → (B, 128, 200)
  └─ concat po kanałach + transpose                 → (B, 200, 384)
  └─ Dropout(0.3)
  └─ pack_padded_sequence → BiLSTM(384 → 64 w każdym kierunku)
       h_n: (2, B, 64)
  └─ concat                                         → (B, 128)
  └─ Dropout(0.3)
  └─ Linear(128 → 1)                                → logit z: (B,)
```

Długość wyjścia splotu z paddingiem \(p\): \(L_{out} = L + 2p - k + 1\) (dla k=4: \(200 + 4 - 4 + 1 = 201\)).

| Warstwa | Wzór | Parametry |
|---------|------|-----------|
| Embedding(61, 64) | \(61 \cdot 64\) | 3 904 |
| Conv1d k=3, 4, 5 | \(24\,704 + 32\,896 + 41\,088\) | 98 688 |
| LSTM w przód (\(d_{in}=384, h=64\)) | \(4(384\cdot64 + 64\cdot64 + 64 + 64)\) | 115 200 |
| LSTM wstecz | jw. | 115 200 |
| Linear(128, 1) | \(128 + 1\) | 129 |
| **Razem** | | **333 121** |

Zgodne z `results/cnn_bilstm/train_info.json` (`trainable_params = 333121`). Najwięcej parametrów ma macierz wejściowa LSTM (\(384 \cdot 256\) na kierunek), bo BiLSTM dostaje 384 cechy CNN zamiast 64-wymiarowego embeddingu.

### 4.5 Funkcja kosztu (BCEWithLogits)
Dla stabilności numerycznej używamy postaci z logitami (ekwiwalent sigmoid + BCE):
\[
\ell(z,y) = \max(z,0) - z y + \log(1+e^{-|z|}).
\]
Średnia po minibatchu; w logach treningu uśredniamy po liczbie przykładów (`loss * batch_size / N`).

### 4.6 Optymalizator Adam
Z bias correction (Kingma & Ba):
\[
\begin{aligned}
m_t &= \beta_1 m_{t-1} + (1-\beta_1)g_t,\\
v_t &= \beta_2 v_{t-1} + (1-\beta_2)g_t^2,\\
\hat{m}_t &= \frac{m_t}{1-\beta_1^t},\quad
\hat{v}_t = \frac{v_t}{1-\beta_2^t},\\
\theta_t &= \theta_{t-1} - \eta \frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}.
\end{aligned}
\]
W projekcie: \(\eta=0.001\).

### 4.7 Trening i early stopping
- batch size **256**, max epok **10**, patience **3** na **val F1**.
- Checkpoint zawiera `state_dict`, konfigurację modelu oraz `vocab` / `vocab_hash`.
- Hardware: NVIDIA GeForce RTX 3060 Laptop GPU.

### 4.8 Baseline: TF-IDF (znakowe n-gramy) + regresja logistyczna
Implementacja: `baseline.py` (scikit-learn), ten sam split train/test co sieci.

**Cechy.** `TfidfVectorizer(analyzer="char", ngram_range=(3, 5), min_df=2, max_features=100000)`:
- tokenami są wszystkie znakowe n-gramy długości 3, 4 i 5 (np. `htt`, `http`, `https`, `.com/`),
- n-gram musi wystąpić w co najmniej 2 URL-ach treningowych (`min_df=2`),
- zostaje \(100\,000\) najczęstszych n-gramów (`max_features`); słownik budowany wyłącznie na train.

Waga n-gramu \(t\) w URL-u \(u\) (domyślne ustawienia scikit-learn, `smooth_idf=True`):
\[
\mathrm{idf}(t) = \ln\frac{1+n}{1+\mathrm{df}(t)} + 1,\qquad
\mathrm{tfidf}(t,u) = \mathrm{tf}(t,u)\cdot \mathrm{idf}(t),
\]
gdzie \(n\) — liczba URL-i treningowych, \(\mathrm{df}(t)\) — liczba URL-i zawierających \(t\), \(\mathrm{tf}(t,u)\) — liczba wystąpień \(t\) w \(u\). Wektor \(\mathbf{x}_u \in \mathbb{R}^{100000}\) jest następnie normalizowany normą L2 (\(\|\mathbf{x}_u\|_2 = 1\)).

**Klasyfikator.** `LogisticRegression(solver="saga", max_iter=1000, random_state=42)`, domyślnie regularyzacja **L2** z \(C = 1.0\):
\[
p(y=1 \mid \mathbf{x}) = \sigma(\mathbf{w}^\top \mathbf{x} + b),
\]
\[
\min_{\mathbf{w},\,b}\; \tfrac{1}{2}\|\mathbf{w}\|_2^2 + C \sum_{i=1}^{n} \log\!\big(1 + e^{-\tilde{y}_i(\mathbf{w}^\top \mathbf{x}_i + b)}\big),\qquad \tilde{y}_i = 2y_i - 1 \in \{-1, 1\}.
\]
Solver `saga` (stochastyczny wariant metody gradientowej z redukcją wariancji) dobrze radzi sobie z rzadkimi macierzami o dużej liczbie cech.

**Liczba parametrów: 100 001** = \(100\,000\) wag \(\mathbf{w}\) (po jednej na cechę TF-IDF) \(+\,1\) bias \(b\) (`results/baseline/train_info.json`: `trainable_params = x_train.shape[1] + 1`). Model nie jest trenowany epokowo, dlatego w tabeli wyników kolumna Epochs ma wartość „-”.

Reprodukcja pełnego eksperymentu:
```bash
# Windows
.\run_all.ps1
# Linux/macOS
bash run_all.sh
```

---

## 5. Ewaluacja

Na zbiorze testowym liczymy:

- **Accuracy** — odsetek poprawnych predykcji,
- **Precision** — \(\mathrm{TP}/(\mathrm{TP}+\mathrm{FP})\),
- **Recall** — \(\mathrm{TP}/(\mathrm{TP}+\mathrm{FN})\) (kluczowe dla phishingu),
- **F1** — średnia harmoniczna precision i recall,
- **ROC-AUC** — jakość rankingowania według \(p\),
- macierz pomyłek (TN, FP, FN, TP).

Baseline: TF-IDF (char 3–5) + LogisticRegression na tym samym splicie (opis w p. 4.8).

---

## 6. Wyniki i wnioski

Tabela z `results/comparison_table.md`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN | Train time (s) | Params | Epochs |
|-------|----------|-----------|--------|----|---------|----|----|----------------|--------|--------|
| cnn | 0.9990 | 1.0000 | 0.9976 | 0.9988 | 0.9993 | 0 | 35 | 100.8 | 102,977 | 4 |
| bilstm | 0.9991 | 1.0000 | 0.9978 | 0.9989 | 0.9995 | 0 | 32 | 428.1 | 70,593 | 10 |
| cnn_bilstm | 0.9991 | 0.9999 | 0.9980 | 0.9990 | 0.9995 | 1 | 29 | 558.3 | 333,121 | 9 |
| baseline | 0.9976 | 1.0000 | 0.9944 | 0.9972 | 0.9991 | 0 | 82 | 18.2 | 100,001 | - |

- **Epochs** = number of epochs actually run (early stopping on val F1, patience 3), not the epoch of the saved checkpoint. Best-val-F1 checkpoint epoch: cnn: 1, bilstm: 9, cnn_bilstm: 6.
- **Params** for `baseline` = weights of the logistic regression (one per TF-IDF feature) + 1 bias; Epochs `-` because the model is fitted by the solver, not trained in epochs.

Objaśnienie (tabela i przypisy generowane przez `compare_models.py`): **Epochs** to liczba faktycznie wykonanych epok, a nie epoka zapisanego checkpointu. Np. CNN osiągnął najlepszy val F1 już w 1. epoce, a early stopping zatrzymał trening po 4. epoce (3 epoki bez poprawy). Dla baseline **Params** = liczba wag regresji logistycznej + bias.

### Interpretacja
- Najwyższy recall phishingu: **cnn_bilstm** (FN = 29, recall = 0.9980).
- Najszybszy model neuronowy: **CNN** (~100.8 s), przy niemal tej samej jakości.
- Hybryda **nieznacznie** poprawia recall/F1 względem CNN i BiLSTM, ale jest wyraźnie wolniejsza i większa.
- Baseline TF-IDF jest mocny, lecz słabszy w recall (FN = 82). Sieci neuronowe lepiej wykrywają phishing przy podobnej precision.
- Wysokie metryki należy interpretować ostrożnie: zbiór zawiera łatwe skróty (końcowy `/`, schemat `http://`, zob. Ograniczenia) oraz możliwy pozostały domain leakage.

### Ograniczenia
1. Tylko string URL.
2. „Legitimate” ≠ strona bezpieczna.
3. Zbiór może się starzeć.
4. Near-dedupe zmniejsza, ale nie eliminuje całkowicie domain leakage.
5. Wysokie metryki in-dataset nie gwarantują skuteczności produkcyjnej.
6. **Bias zbioru danych i shortcut learning** (opis poniżej).

#### Bias zbioru danych (shortcut learning)
Skrypt `python analysis/dataset_bias.py` liczy udział phishingu w grupach URL-i po czyszczeniu (train + val + test, 231 747 URL-i, ogólny udział phishingu 41,83%):

| Grupa | Liczba URL | Phishing | Udział phishingu |
|-------|-----------|----------|------------------|
| kończy się na `/` | 34 725 | 34 725 | 100,00% |
| nie kończy się na `/` | 197 022 | 62 215 | 31,58% |
| schemat `http://` | 49 929 | 49 929 | 100,00% |
| schemat `https://` | 181 818 | 47 011 | 25,86% |

W PhiUSIIL **każdy** oczyszczony URL zakończony `/` oraz **każdy** URL z `http://` ma etykietę phishing. Są to cechy formatu zapisu, a nie treści strony, więc model może osiągać bardzo wysokie metryki, ucząc się „skrótów” (shortcut learning) zamiast ogólnych wzorców phishingu.

Przykład z rzeczywistych uruchomień `infer.py` (P(phishing), próg 0,5):

| URL | cnn | bilstm | cnn_bilstm |
|-----|-----|--------|------------|
| `https://www.wikipedia.org/` | 0,7481 → phishing | 0,9899 → phishing | 0,9979 → phishing |
| `https://www.wikipedia.org` | 0,0004 → legitimate | 0,0002 → legitimate | 0,0002 → legitimate |

Dodanie jednego znaku `/` zmienia decyzję wszystkich trzech modeli dla znanej, legalnej strony. Wniosek: wyniki ~99,9% opisują skuteczność na rozkładzie PhiUSIIL, a nie zdolność generalizacji na dowolne URL-e. Możliwe usprawnienia: normalizacja końcowego `/` i schematu przed treningiem, zbalansowanie tych grup lub test na innym zbiorze (cross-dataset).

---

## 7. Jak uruchomić i zreplikować wyniki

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
```

Lub jednym skryptem: `run_all.ps1` / `run_all.sh`.

Gotowe wagi: `python download_model.py` pobiera `pretrained_models.zip` z GitHub Release v1.0, rozpakowuje `results/<model>/best_model.pt` i usuwa archiwum (opcja `--keep-archive` je zachowuje).  
Pakowanie własnych wag do nowego release: `.\pack_models.ps1`.

Checkpointy są wczytywane wyłącznie przez `torch.load(weights_only=True)`. Przy błędzie `evaluate.py` / `infer.py` wypisują ścieżkę pliku i kończą się kodem 1; flaga `--allow-unsafe-load` (tylko dla zaufanych starszych plików) dopuszcza `weights_only=False`.
