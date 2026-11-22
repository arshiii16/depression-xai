"""Fine-tune DistilBERT for depression-related language classification.

Training uses train.csv.
Checkpoint selection and evaluation use dev.csv only.
The test set is reserved for final evaluation.
"""

from __future__ import annotations

import argparse
import inspect
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from datasets import Dataset
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)


ROOT = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT / "data" / "processed"
MODELS_DIR = ROOT / "models"
RESULTS_DIR = ROOT / "results"

BASE_MODEL = "distilbert-base-uncased"

LABEL_NAMES = {
    0: "Normal",
    1: "Depression",
}


def set_seed(seed):
    """Set random seeds for reproducibility."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_dataset(split, tokenizer, max_length):
    """Load and tokenize a processed dataset split."""

    path = DATA_DIR / f"{split}.csv"

    frame = pd.read_csv(path).dropna(
        subset=["text", "label"]
    )

    frame["label"] = frame["label"].astype(int)

    if not frame["label"].isin([0, 1]).all():
        raise ValueError(f"Unexpected labels in {path}")

    dataset = Dataset.from_pandas(
        frame[["text", "label"]],
        preserve_index=False,
    )

    def tokenize(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    dataset = dataset.map(
        tokenize,
        batched=True,
        desc=f"Tokenizing {split}",
    )

    dataset = dataset.remove_columns(["text"])

    print(f"{split}: {len(dataset)} samples")

    return dataset


def compute_metrics(eval_prediction):
    """Calculate classification metrics for validation."""

    logits = eval_prediction.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)
    labels = eval_prediction.label_ids

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            labels,
            predictions,
            average="macro",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(
            accuracy_score(labels, predictions)
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(labels, predictions)
        ),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(f1),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--epochs",
        type=float,
        default=3,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
    )

    parser.add_argument(
        "--max-length",
        type=int,
        default=256,
    )

    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-5,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    # 1. Verify CUDA.
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU unavailable. "
            "Run python -m src.gpu_check first."
        )

    print("GPU:", torch.cuda.get_device_name(0))
    print(
        "GPU memory:",
        round(
            torch.cuda.get_device_properties(0)
            .total_memory / (1024 ** 3),
            2,
        ),
        "GiB",
    )

    set_seed(args.seed)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # 2. Load tokenizer.
    tokenizer = AutoTokenizer.from_pretrained(
        BASE_MODEL
    )

    # 3. Load train and dev only.
    train_dataset = load_dataset(
        "train",
        tokenizer,
        args.max_length,
    )

    dev_dataset = load_dataset(
        "dev",
        tokenizer,
        args.max_length,
    )

    # 4. Load pretrained DistilBERT.
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE_MODEL,
        num_labels=2,
        id2label=LABEL_NAMES,
        label2id={
            name: index
            for index, name in LABEL_NAMES.items()
        },
    )

    # 5. Configure training.
    checkpoint_dir = MODELS_DIR / "distilbert_run"

    training_kwargs = {
        "output_dir": str(checkpoint_dir),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size * 2,
        "learning_rate": args.learning_rate,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "logging_strategy": "steps",
        "logging_steps": 100,
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "save_total_limit": 2,
        "seed": args.seed,
        "data_seed": args.seed,
        "report_to": "none",
        "fp16": True,
        "dataloader_num_workers": 0,
    }

    # Support both old and newer Transformers APIs.
    signature = inspect.signature(
        TrainingArguments.__init__
    ).parameters

    if "eval_strategy" in signature:
        training_kwargs["eval_strategy"] = "epoch"
    else:
        training_kwargs["evaluation_strategy"] = "epoch"

    training_args = TrainingArguments(
        **training_kwargs
    )

    data_collator = DataCollatorWithPadding(
        tokenizer=tokenizer
    )

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": dev_dataset,
        "data_collator": data_collator,
        "compute_metrics": compute_metrics,
    }

    trainer_signature = inspect.signature(
        Trainer.__init__
    ).parameters

    if "processing_class" in trainer_signature:
        trainer_kwargs["processing_class"] = tokenizer
    else:
        trainer_kwargs["tokenizer"] = tokenizer

    trainer = Trainer(**trainer_kwargs)

    # 6. Fine-tune DistilBERT.
    print("\nStarting DistilBERT training...")

    training_output = trainer.train()

    print("\nTraining completed.")

    # 7. Evaluate best checkpoint on dev only.
    # load_best_model_at_end=True automatically reloads it.
    dev_metrics = trainer.evaluate(
        eval_dataset=dev_dataset,
        metric_key_prefix="dev",
    )

    # 8. Generate confusion matrix and classification report.
    dev_predictions = trainer.predict(
        dev_dataset,
        metric_key_prefix="dev",
    )

    logits = dev_predictions.predictions

    if isinstance(logits, tuple):
        logits = logits[0]

    predicted_labels = np.argmax(
        logits,
        axis=-1,
    )

    actual_labels = dev_predictions.label_ids

    confusion = confusion_matrix(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
    ).tolist()

    class_report = classification_report(
        actual_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=["Normal", "Depression"],
        output_dict=True,
        zero_division=0,
    )

    # 9. Save model and tokenizer.
    final_model_dir = MODELS_DIR / "distilbert_final"

    trainer.save_model(str(final_model_dir))

    tokenizer.save_pretrained(
        str(final_model_dir)
    )

    # 10. Save training history.
    history_path = (
        RESULTS_DIR / "distilbert_training_history.json"
    )

    history_path.write_text(
        json.dumps(
            trainer.state.log_history,
            indent=2,
        ),
        encoding="utf-8",
    )

    # 11. Save reproducible experiment results.
    results = {
        "model": BASE_MODEL,
        "seed": args.seed,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "learning_rate": args.learning_rate,
        "train_samples": len(train_dataset),
        "dev_samples": len(dev_dataset),
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_validation_metric": trainer.state.best_metric,
        "training_metrics": training_output.metrics,
        "validation_metrics": dev_metrics,
        "confusion_matrix": confusion,
        "classification_report": class_report,
        "test_evaluated": False,
    }

    metrics_path = (
        RESULTS_DIR / "distilbert_metrics.json"
    )

    metrics_path.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    # 12. Print final validation results.
    print("\nFINAL VALIDATION RESULTS")

    print(
        "Accuracy:",
        round(dev_metrics["dev_accuracy"], 4),
    )

    print(
        "Macro F1:",
        round(dev_metrics["dev_macro_f1"], 4),
    )

    print(
        "Balanced accuracy:",
        round(
            dev_metrics["dev_balanced_accuracy"],
            4,
        ),
    )

    print("\nConfusion matrix:")
    print(confusion)

    print("\nSelected checkpoint:")
    print(trainer.state.best_model_checkpoint)

    print("\nSaved model:")
    print(final_model_dir)

    print("\nSaved metrics:")
    print(metrics_path)


if __name__ == "__main__":
    main()