# Sprawozdanie — Wykrywanie phishingowych URL (CNN / BiLSTM / Hybrid)

Liczby poniżej pochodzą z `data/processed/meta.json` oraz `results/*/test_metrics.json`
i `results/comparison_table.md` po uruchomieniu `run_all.ps1`.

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

Liczba parametrów CNN (po aktualnym vocabu): **102977** (`results/cnn/train_info.json`).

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

Parametry BiLSTM: **70593**.

### 4.4 Hybryda CNN + BiLSTM
1. Embedding,
2. równoległe Conv1d (z paddingiem zachowującym długość; wyrównanie przez `adaptive_avg_pool1d` gdy trzeba),
3. BiLSTM na sekwencji cech CNN,
4. warstwa liniowa → logit.

Parametry hybrydy: **333121**.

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

Baseline: TF-IDF (char 3–5) + LogisticRegression na tym samym splocie.

---

## 6. Wyniki i wnioski

Tabela z `results/comparison_table.md`:

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | FP | FN | Train time (s) | Params | Epochs |
|-------|----------|-----------|--------|----|---------|----|----|----------------|--------|--------|
| cnn | 0.9990 | 1.0000 | 0.9976 | 0.9988 | 0.9993 | 0 | 35 | 100.8 | 102,977 | 4 |
| bilstm | 0.9991 | 1.0000 | 0.9978 | 0.9989 | 0.9995 | 0 | 32 | 428.1 | 70,593 | 10 |
| cnn_bilstm | 0.9991 | 0.9999 | 0.9980 | 0.9990 | 0.9995 | 1 | 29 | 558.3 | 333,121 | 9 |
| baseline | 0.9976 | 1.0000 | 0.9944 | 0.9972 | 0.9991 | 0 | 82 | 18.2 | 100,001 | 1 |

### Interpretacja
- Najwyższy recall phishingu: **cnn_bilstm** (FN = 29, recall = 0.9980).
- Najszybszy model neuronowy: **CNN** (~100.8 s), przy niemal tej samej jakości.
- Hybryda **nieznacznie** poprawia recall/F1 względem CNN i BiLSTM, ale jest wyraźnie wolniejsza i większa.
- Baseline TF-IDF jest mocny, lecz słabszy w recall (FN = 82). Sieci neuronowe lepiej wykrywają phishing przy podobnej precision.
- Wysokie metryki należy interpretować ostrożnie (łatwe wzorce w zbiorze / pozostały domain leakage).

### Ograniczenia
1. Tylko string URL.
2. „Legitimate” ≠ strona bezpieczna.
3. Zbiór może się starzeć.
4. Near-dedupe zmniejsza, ale nie eliminuje całkowicie domain leakage.
5. Wysokie metryki in-dataset nie gwarantują skuteczności produkcyjnej.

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

Pakowanie wag: `.\pack_models.ps1`  
Pobranie wag (po ustawieniu URL): `python download_model.py`.
