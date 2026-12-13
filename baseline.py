"""
Classical baseline: character TF-IDF (3-5 grams) + Logistic Regression.

Uses the same prepared train/test split as the neural models.

Example:
    python baseline.py
"""

from __future__ import annotations

import time

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.config import RANDOM_SEED, RESULTS_DIR, TEST_CSV, TRAIN_CSV
from src.metrics import (
    compute_binary_metrics,
    confusion_counts,
    plot_confusion_matrix,
    plot_roc_curve,
    save_json,
)


def main() -> int:
    if not TRAIN_CSV.exists() or not TEST_CSV.exists():
        print("Missing processed data. Run: python prepare_data.py")
        return 1

    train_df = pd.read_csv(TRAIN_CSV)
    test_df = pd.read_csv(TEST_CSV)

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(3, 5),
        min_df=2,
        max_features=100_000,
    )
    start = time.perf_counter()
    x_train = vectorizer.fit_transform(train_df["URL"].astype(str))
    x_test = vectorizer.transform(test_df["URL"].astype(str))

    clf = LogisticRegression(
        max_iter=1000,
        solver="saga",
        random_state=RANDOM_SEED,
    )
    clf.fit(x_train, train_df["label"].astype(int))
    elapsed = time.perf_counter() - start

    if hasattr(clf, "predict_proba"):
        y_prob = clf.predict_proba(x_test)[:, 1]
    else:
        y_prob = clf.decision_function(x_test)

    y_true = test_df["label"].astype(float).tolist()
    y_prob_list = y_prob.tolist()
    metrics = compute_binary_metrics(y_true, y_prob_list)
    cm = confusion_counts(y_true, y_prob_list)

    out_dir = RESULTS_DIR / "baseline"
    out_dir.mkdir(parents=True, exist_ok=True)

    save_json(
        {
            "model": "baseline",
            "test_loss": None,
            "metrics": metrics,
            "confusion": cm,
        },
        out_dir / "test_metrics.json",
    )
    save_json(
        {
            "model": "baseline",
            "device": "cpu",
            "gpu_name": None,
            "trainable_params": int(x_train.shape[1]) + 1,
            "epochs_ran": None,
            "best_val_f1": None,
            "training_seconds": elapsed,
            "batch_size": None,
            "learning_rate": None,
            "seed": RANDOM_SEED,
            "description": "TF-IDF char 3-5 grams + LogisticRegression",
        },
        out_dir / "train_info.json",
    )
    plot_confusion_matrix(
        y_true,
        y_prob_list,
        out_dir / "confusion_matrix.png",
        title="baseline — confusion matrix (test)",
    )
    plot_roc_curve(
        y_true,
        y_prob_list,
        out_dir / "roc_curve.png",
        title="baseline — ROC (test)",
    )

    print("Baseline TF-IDF + LogisticRegression")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")
    print(f"Confusion: TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}")
    print(f"Training time: {elapsed:.1f} s")
    print(f"Saved: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
