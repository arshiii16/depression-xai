"""Reproducible majority baseline and TF-IDF + Logistic Regression.

Train models on the training set and select hyperparameters using
the validation set only. The test set is reserved for final evaluation.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd

from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    balanced_accuracy_score,
)
from sklearn.pipeline import Pipeline


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
MODELS = ROOT / "models"


def report(model, X, y):
    """Evaluate a model and return classification metrics."""

    predictions = model.predict(X)

    return {
        "macro_f1": float(
            f1_score(y, predictions, average="macro")
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(y, predictions)
        ),
        "confusion_matrix": confusion_matrix(
            y, predictions, labels=[0, 1]
        ).tolist(),
        "classification_report": classification_report(
            y,
            predictions,
            output_dict=True,
            zero_division=0,
        ),
    }


def main():
    # 1. Load only training and validation data.
    # The test set must remain untouched.
    frames = {
        split: pd.read_csv(
            DATA / f"{split}.csv"
        ).dropna(subset=["text", "label"])
        for split in ("train", "dev")
    }

    Xtr = frames["train"]["text"]
    ytr = frames["train"]["label"].astype(int)

    Xdev = frames["dev"]["text"]
    ydev = frames["dev"]["label"].astype(int)

    print(f"Training samples: {len(Xtr)}")
    print(f"Validation samples: {len(Xdev)}")

    # 2. Majority-class baseline.
    majority = DummyClassifier(
        strategy="most_frequent"
    )

    majority.fit(Xtr, ytr)

    results = {
        "majority": {
            "dev": report(majority, Xdev, ydev)
        }
    }

    print(
        "Majority baseline macro F1:",
        round(results["majority"]["dev"]["macro_f1"], 4)
    )

    # 3. Train TF-IDF + Logistic Regression models.
    # Tune regularization strength using validation macro F1.
    candidates = {}

    for C in (0.1, 1.0, 10.0):
        print(f"Training TF-IDF + Logistic Regression with C={C}")

        clf = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    max_features=20000,
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "classifier",
                LogisticRegression(
                    C=C,
                    max_iter=1000,
                    random_state=42,
                ),
            ),
        ])

        # Fit only on training data.
        clf.fit(Xtr, ytr)

        # Evaluate only on validation data.
        dev_predictions = clf.predict(Xdev)

        dev_macro_f1 = f1_score(
            ydev,
            dev_predictions,
            average="macro",
        )

        candidates[C] = (dev_macro_f1, clf)

        print(
            f"Validation macro F1 (C={C}): "
            f"{dev_macro_f1:.4f}"
        )

    # 4. Select the model with the best validation macro F1.
    best_c = max(
        candidates,
        key=lambda c: candidates[c][0]
    )

    best_model = candidates[best_c][1]

    print(f"Best regularization parameter: C={best_c}")

    results["tfidf_logreg"] = {
        "selected_C": best_c,
        "dev": report(best_model, Xdev, ydev),
    }

    # 5. Save the best trained model and validation metrics.
    RESULTS.mkdir(parents=True, exist_ok=True)
    MODELS.mkdir(parents=True, exist_ok=True)

    joblib.dump(
        best_model,
        MODELS / "tfidf_logreg.joblib"
    )

    metrics_path = RESULTS / "baseline_metrics.json"

    metrics_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # 6. Print final validation results.
    summary = {
        model_name: {
            "dev_macro_f1": round(
                model_results["dev"]["macro_f1"], 4
            )
        }
        for model_name, model_results in results.items()
    }

    print("\nFinal validation results:")
    print(json.dumps(summary, indent=2))

    print(f"\nSelected C: {best_c}")
    print(f"Model saved to: {MODELS / 'tfidf_logreg.joblib'}")
    print(f"Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()