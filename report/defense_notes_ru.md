# Шпаргалка к защите (кратко)

## Задача
Бинарная классификация URL: `0` = legitimate, `1` = phishing.  
Вход — только строка URL (символы), не HTML сайта.

## Preprocessing
1. Берём `URL` + `label` из PhiUSIIL  
2. Remap: `project = 1 - original` (в датасете было наоборот)  
3. Удаляем дубликаты  
4. Split 70/15/15, seed 42, stratified  
5. Vocab символов **только из train**  
6. Encode + pad/truncate до `max_len=200`

## CNN
Embedding → несколько Conv1d (окна 3/4/5) → ReLU → max-pool → Linear → logit  
Ищет **локальные** паттерны символов.

## BiLSTM
Embedding → BiLSTM (pack_padded_sequence) → concat forward/backward → Linear  
Смотрит последовательность **в обе стороны**, игнорируя padding.

## Hybrid CNN+BiLSTM
Embedding → CNN (локальные признаки) → BiLSTM → Linear  
CNN достаёт паттерны, BiLSTM связывает их по длине URL.

## Loss / optimizer
- `BCEWithLogitsLoss` (стабильнее, чем Sigmoid + BCE)  
- Adam, lr=1e-3  
- Early stopping по val F1

## Метрики
- Accuracy — общая доля верных  
- Precision — из предсказанных phishing сколько реально phishing  
- **Recall** — из всех phishing сколько поймали (важен: FN опасны)  
- F1 — баланс precision/recall  
- ROC-AUC — качество ранжирования по вероятности  
- FP = ложная тревога, FN = пропущенный phishing

## Ограничения (обязательно сказать)
- Только URL, не поведение сайта  
- «Legitimate» ≠ сайт безопасен  
- Датасет может устареть  
- Возможна domain leakage при URL-level split  
- Очень высокие метрики на PhiUSIIL могут быть из‑за лёгких паттернов в данных — нужна осторожность в выводах
