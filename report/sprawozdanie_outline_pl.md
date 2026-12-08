# Zarys sprawozdania (do rozbudowy)

## 1. Opis projektu
Wykrywanie phishingowych URL za pomocą głębokich sieci neuronowych (CNN, BiLSTM, CNN+BiLSTM).

## 2. Sformułowanie problemu
Klasyfikacja binarna:
\[
f: \mathcal{U} \rightarrow \{0,1\}
\]
gdzie \(0\) = legitimate, \(1\) = phishing. Wejście: sekwencja znaków URL.

## 3. Dane wejściowe/wyjściowe
- Źródło: PhiUSIIL (UCI), CC BY 4.0
- Wejście: URL (string), wyjście: etykieta + prawdopodobieństwo
- Preprocessing: remap etykiet, deduplikacja, split 70/15/15, vocab znakowy, padding do 200

## 4. Opis algorytmu
- Embedding znaków
- CNN / BiLSTM / hybryda
- Loss: BCEWithLogitsLoss
- Optymalizator: Adam
- Early stopping na val F1

## 5. Trening i ewaluacja
Komendy z README. Metryki: Accuracy, Precision, Recall, F1, ROC-AUC, macierz pomyłek.

## 6. Wyniki
Tabela z README + wykresy z `results/`.

## 7. Wnioski i ograniczenia
CNN wystarczający; hybryda nie daje wyraźnej poprawy; ograniczenia URL-only i możliwe domain leakage.
