"""Final, one-time held-out evaluation of the frozen NLP classifiers.

Run only after all model choices are finalized:
    python -m src.evaluate_test

Reads train/dev ONLY to audit exact normalized cross-split overlap. Predicts on
held-out test.csv using existing, saved model artifacts. Does not refit or tune.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"
RESULTS = ROOT / "results" / "final_test"
LABEL_NAMES = ["Normal", "Depression"]


def normalize_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_split(name: str) -> pd.DataFrame:
    path = DATA / f"{name}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Missing dataset: {path}")
    df = pd.read_csv(path)
    if not {"text", "label"}.issubset(df.columns):
        raise ValueError(f"{path.name}: expected 'text' and 'label' columns")
    if df[["text", "label"]].isna().any().any():
        raise ValueError(f"{path.name}: missing text or label values")
    if not df["text"].map(lambda x: isinstance(x, str) and bool(x.strip())).all():
        raise ValueError(f"{path.name}: empty or non-string text values")
    if not df["label"].isin([0, 1]).all():
        raise ValueError(f"{path.name}: labels must be 0 or 1")
    df["label"] = df["label"].astype(int)
    return df


def audit_splits(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame) -> dict:
    keys = {
        "train": train["text"].map(normalize_text),
        "dev": dev["text"].map(normalize_text),
        "test": test["text"].map(normalize_text),
    }
    audit = {
        "split_sizes": {key: len(values) for key, values in keys.items()},
        "within_split_duplicates": {
            key: int(values.duplicated().sum()) for key, values in keys.items()
        },
        "cross_split_exact_overlap_unique_texts": {
            f"{a}_{b}": len(set(keys[a]) & set(keys[b]))
            for a, b in (("train", "dev"), ("train", "test"), ("dev", "test"))
        },
        "limitations": [
            "Exact normalized overlap audit does not detect paraphrases or near duplicates.",
            "Author-level leakage cannot be ruled out without author identifiers.",
            "Test labels are dataset categories, not clinical diagnoses.",
        ],
    }
    if any(audit["within_split_duplicates"].values()) or any(
        audit["cross_split_exact_overlap_unique_texts"].values()
    ):
        raise RuntimeError(
            "Exact duplicate/overlap audit failed. Test evaluation stopped. "
            + json.dumps(audit, indent=2)
        )
    return audit


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    p, r, f, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    return {
        "n": int(len(y_true)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro")),
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=[0, 1]).tolist(),
        "per_class": {
            name: {
                "precision": float(p[i]),
                "recall": float(r[i]),
                "f1": float(f[i]),
                "support": int(support[i]),
            }
            for i, name in enumerate(LABEL_NAMES)
        },
        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=[0, 1],
            target_names=LABEL_NAMES,
            output_dict=True,
            zero_division=0,
        ),
    }


@torch.inference_mode()
def predict_transformer(
    texts: list[str], model_dir: Path, batch_size: int, max_length: int, device: torch.device
) -> np.ndarray:
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(model_dir), local_files_only=True
    ).to(device)
    if model.config.num_labels != 2:
        raise ValueError("Expected a binary DistilBERT classifier")
    model.eval()
    predictions: list[int] = []
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        features = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        features = {name: tensor.to(device) for name, tensor in features.items()}
        logits = model(**features).logits
        predictions.extend(logits.argmax(dim=-1).cpu().tolist())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return np.asarray(predictions, dtype=int)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.max_length != 256:
        parser.error("Keep --max-length=256, matching the frozen training setup")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # Only the test set is used for evaluation. Train/dev are read for audit only.
    train, dev, test = (load_split(name) for name in ("train", "dev", "test"))
    audit = audit_splits(train, dev, test)
    print("Exact normalized overlap audit passed:", audit["cross_split_exact_overlap_unique_texts"])
    del train, dev

    tfidf_path = MODELS / "tfidf_logreg.joblib"
    bert_path = MODELS / "distilbert_final"
    if not tfidf_path.is_file():
        raise FileNotFoundError(tfidf_path)
    if not bert_path.is_dir():
        raise FileNotFoundError(bert_path)
    print("Loading saved models. No training or hyperparameter tuning will occur.")

    texts = test["text"].tolist()
    y_true = test["label"].to_numpy(dtype=int)
    tfidf_model = joblib.load(tfidf_path)  # Only load artifacts you created/trust.
    tfidf_pred = np.asarray(tfidf_model.predict(texts), dtype=int)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("DistilBERT inference device:", device)
    bert_pred = predict_transformer(texts, bert_path, args.batch_size, args.max_length, device)

    results = {
        "evaluation": "final_held_out_test",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "test_n": int(len(test)),
        "test_class_counts": {name: int((y_true == i).sum()) for i, name in enumerate(LABEL_NAMES)},
        "labels": {"0": "Normal", "1": "Depression"},
        "config": {
            "seed": args.seed,
            "distilbert_batch_size": args.batch_size,
            "distilbert_max_length": args.max_length,
            "model_selection": "completed previously on dev; no selection on test",
        },
        "model_artifacts": {
            "tfidf_joblib_sha256": sha256_file(tfidf_path),
            "distilbert_directory": str(bert_path),
        },
        "data_artifacts_sha256": {
            name: sha256_file(DATA / f"{name}.csv") for name in ("train", "dev", "test")
        },
        "audit": audit,
        "tfidf_logreg": evaluate(y_true, tfidf_pred),
        "distilbert": evaluate(y_true, bert_pred),
        "limitations": [
            "Do not tune, modify, or select models based on these final test results.",
            "Test set has 496 examples and may not represent real-world prevalence.",
            "No author-level or near-duplicate disjointness guarantee.",
        ],
    }

    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "test_metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    # Export labels/predictions only; do not export raw potentially sensitive posts.
    pd.DataFrame({
        "test_row": np.arange(len(y_true), dtype=int),
        "true_label": y_true,
        "tfidf_prediction": tfidf_pred,
        "distilbert_prediction": bert_pred,
    }).to_csv(RESULTS / "test_predictions.csv", index=False)

    for name in ("tfidf_logreg", "distilbert"):
        scores = results[name]
        print(f"\n{name}: accuracy={scores['accuracy']:.4f}, macro_f1={scores['macro_f1']:.4f}, "
              f"balanced_accuracy={scores['balanced_accuracy']:.4f}")
        print("Confusion matrix [Normal, Depression]:", scores["confusion_matrix"])
        for label_name, line in scores["per_class"].items():
            print(f"  {label_name}: precision={line['precision']:.4f}, "
                  f"recall={line['recall']:.4f}, F1={line['f1']:.4f}, n={line['support']}")
    print("\nSaved final results to:", RESULTS)
    print("Test evaluation complete. Do not change model choices based on these scores.")


if __name__ == "__main__":
    main()