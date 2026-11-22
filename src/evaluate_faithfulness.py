"""Evaluate SHAP-guided vs random token deletion on validation texts.

SHAP explains predicted-class *probabilities*. Deletion effects are measured
using both probability and binary logit margin for the original predicted class.
Only data/processed/dev.csv is read. The held-out test set is never accessed.

Example:
    python -m src.evaluate_faithfulness --samples-per-class 50 --random-trials 10
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import shap
import torch
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "processed" / "dev.csv"
MODEL_PATH = ROOT / "models" / "distilbert_final"
RESULTS_DIR = ROOT / "results" / "faithfulness"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples-per-class", type=int, default=50)
    parser.add_argument("--random-trials", type=int, default=10)
    parser.add_argument("--top-k", type=int, default=2)
    parser.add_argument("--min-words", type=int, default=5)
    parser.add_argument("--max-words", type=int, default=80)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-evals", type=int, default=500)
    parser.add_argument("--bootstrap-resamples", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=RESULTS_DIR)
    return parser.parse_args()


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_examples(args: argparse.Namespace) -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH).dropna(subset=["text", "label"]).copy()
    df["label"] = df["label"].astype(int)
    df["source_index"] = df.index
    df["word_count"] = df["text"].astype(str).str.split().str.len()
    df = df[df["word_count"].between(args.min_words, args.max_words)].copy()
    if not df["label"].isin([0, 1]).all():
        raise ValueError("Validation labels must be 0 (Normal) or 1 (Depression).")

    # Stratified, reproducible sampling; sorted to preserve stable evaluation order.
    parts = []
    for label in (0, 1):
        pool = df[df["label"] == label]
        if len(pool) < args.samples_per_class:
            raise ValueError(
                f"Only {len(pool)} eligible examples for class {label}; "
                f"requested {args.samples_per_class}. Change word limits or sample count."
            )
        parts.append(pool.sample(n=args.samples_per_class, random_state=args.seed))
    return (
        pd.concat(parts, ignore_index=True)
        .sort_values(["label", "source_index"])
        .reset_index(drop=True)
    )


def clean_deleted_text(segments: list[str], removed: set[int]) -> str:
    modified = "".join(segment for i, segment in enumerate(segments) if i not in removed)
    modified = re.sub(r"\s+", " ", modified).strip()
    modified = re.sub(r"\s+([.,!?;:])", r"\1", modified)
    return modified


def is_valid_segment(segment: str, tokenizer) -> bool:
    stripped = segment.strip()
    specials = set(tokenizer.all_special_tokens)
    return bool(stripped) and stripped not in specials and any(c.isalnum() for c in stripped)


def summarize(frame: pd.DataFrame, bootstrap_resamples: int, seed: int) -> dict:
    """Summaries + paired *example-level* percentile bootstrap intervals."""
    cols = [
        "shap_prob_drop", "random_prob_drop_mean", "paired_prob_difference",
        "shap_margin_drop", "random_margin_drop_mean", "paired_margin_difference",
    ]
    rng = np.random.default_rng(seed + 100_003)
    summary = {}
    for name, subset in [
        ("overall", frame),
        ("predicted_normal", frame[frame["predicted_label"] == 0]),
        ("predicted_depression", frame[frame["predicted_label"] == 1]),
    ]:
        if subset.empty:
            summary[name] = {"n": 0}
            continue
        out = {"n": int(len(subset))}
        for col in cols:
            v = subset[col].to_numpy(dtype=float)
            out[col] = {"mean": float(v.mean()), "median": float(np.median(v))}
        for col in ("paired_prob_difference", "paired_margin_difference"):
            v = subset[col].to_numpy(dtype=float)
            # Paired bootstrap: resample rows, not individual deletions.
            indices = rng.integers(0, len(v), size=(bootstrap_resamples, len(v)))
            means = v[indices].mean(axis=1)
            out[col]["bootstrap_ci_95"] = [float(x) for x in np.quantile(means, [0.025, 0.975])]
            out[col]["fraction_positive"] = float(np.mean(v > 0))
        summary[name] = out
    return summary


def main() -> None:
    args = parse_args()
    if args.samples_per_class < 1 or args.random_trials < 1 or args.top_k < 1:
        raise ValueError("Samples per class, random trials, and top-k must be positive.")
    if args.bootstrap_resamples < 1 or args.max_length < 8 or args.batch_size < 1:
        raise ValueError("Invalid resampling, max-length, or batch-size setting.")
    if args.min_words < 1 or args.max_words < args.min_words:
        raise ValueError("Invalid word-count range.")

    set_seeds(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH).to(device)
    model.eval()

    @torch.inference_mode()
    def predict_logits(texts) -> np.ndarray:
        # SHAP may pass numpy arrays; batch consistently.
        if isinstance(texts, str):
            texts = [texts]
        texts = [str(x) for x in list(texts)]
        blocks = []
        for start in range(0, len(texts), args.batch_size):
            batch = texts[start:start + args.batch_size]
            encoded = tokenizer(
                batch, padding=True, truncation=True,
                max_length=args.max_length, return_tensors="pt",
            )
            encoded = {k: v.to(device) for k, v in encoded.items()}
            blocks.append(model(**encoded).logits.float().cpu().numpy())
        return np.concatenate(blocks, axis=0)

    def predict_probabilities(texts) -> np.ndarray:
        logits = predict_logits(texts).astype(np.float64)
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        return exp_logits / exp_logits.sum(axis=1, keepdims=True)

    masker = shap.maskers.Text(tokenizer)
    explainer = shap.Explainer(
        predict_probabilities, masker,
        output_names=["Normal", "Depression"], algorithm="partition",
    )

    samples = select_examples(args)
    # Retain source row IDs (not the raw mental-health text) in output.
    sample_meta = samples[["source_index", "label", "word_count"]].rename(columns={"label": "true_label"})
    sample_meta.to_csv(args.output_dir / "sample_manifest.csv", index=False)
    results: list[dict] = []
    skipped: list[dict] = []
    for _, row in tqdm(samples.iterrows(), total=len(samples), desc="SHAP faithfulness"):
        text = str(row["text"])
        source_index = int(row["source_index"])
        original_logits = predict_logits([text])[0].astype(float)
        predicted = int(np.argmax(original_logits))
        original_margin = float(original_logits[predicted] - original_logits[1 - predicted])
        original_prob = float(predict_probabilities([text])[0, predicted])

        # SHAP's partition explainer generally requires >= 2*num_features - 1 evals.
        # Count masker features and raise the cap dynamically if necessary.
        feature_count = int(masker.shape(text)[1])
        budget = max(args.max_evals, 2 * feature_count + 1)
        explanation = explainer([text], max_evals=budget)[0, :, predicted]
        segments = [str(x) for x in explanation.data]
        values = np.asarray(explanation.values, dtype=float).reshape(-1)
        if len(segments) != len(values):
            skipped.append({"source_index": source_index, "reason": "attribution length mismatch"})
            continue
        if "".join(segments).strip() != text.strip():
            skipped.append({"source_index": source_index, "reason": "segment reconstruction mismatch"})
            continue
        valid = [i for i, token in enumerate(segments) if is_valid_segment(token, tokenizer)]
        if len(valid) <= args.top_k:
            skipped.append({"source_index": source_index, "reason": "too few deletable segments"})
            continue
        ranked = sorted(valid, key=lambda i: (-values[i], i))
        top = ranked[:args.top_k]
        shap_text = clean_deleted_text(segments, set(top))
        if not shap_text:
            skipped.append({"source_index": source_index, "reason": "SHAP deletion removes whole text"})
            continue

        # Use an independent, per-example RNG so skipping a sample doesn't change
        # the random trials for every subsequent sample.
        sample_rng = np.random.default_rng(np.random.SeedSequence([args.seed, source_index]))
        random_texts = []
        for _trial in range(args.random_trials):
            choices = sample_rng.choice(valid, size=args.top_k, replace=False)
            random_texts.append(clean_deleted_text(segments, set(map(int, choices))))
        if any(not t for t in random_texts):
            skipped.append({"source_index": source_index, "reason": "random deletion removes whole text"})
            continue

        logits = predict_logits([shap_text] + random_texts).astype(np.float64)
        margins = logits[:, predicted] - logits[:, 1 - predicted]
        logits_stable = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits_stable)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        class_probs = probs[:, predicted]
        shap_prob_drop = original_prob - float(class_probs[0])
        random_prob_drops = original_prob - class_probs[1:]
        shap_margin_drop = original_margin - float(margins[0])
        random_margin_drops = original_margin - margins[1:]
        results.append({
            "source_index": source_index,
            "text_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "true_label": int(row["label"]),
            "predicted_label": predicted,
            "correct": int(predicted == int(row["label"])),
            "word_count": int(row["word_count"]),
            "shap_feature_count": feature_count,
            "original_prob": original_prob,
            "original_margin": original_margin,
            "top_segments": " | ".join(segments[i].strip() for i in top),
            "shap_prob_drop": shap_prob_drop,
            "random_prob_drop_mean": float(random_prob_drops.mean()),
            "random_prob_drop_std": float(random_prob_drops.std()),
            "paired_prob_difference": shap_prob_drop - float(random_prob_drops.mean()),
            "shap_margin_drop": shap_margin_drop,
            "random_margin_drop_mean": float(random_margin_drops.mean()),
            "random_margin_drop_std": float(random_margin_drops.std()),
            "paired_margin_difference": shap_margin_drop - float(random_margin_drops.mean()),
        })

    if not results:
        raise RuntimeError("No usable examples. Inspect skipped_samples.csv and check SHAP token alignment.")
    result_df = pd.DataFrame(results)
    result_df.to_csv(args.output_dir / "per_example_results.csv", index=False)
    pd.DataFrame(skipped, columns=["source_index", "reason"]).to_csv(
        args.output_dir / "skipped_samples.csv", index=False,
    )
    metadata = {
        "experiment": "SHAP-probability-ranked top-k segment deletion vs random segment deletion",
        "data": str(DATA_PATH), "model": str(MODEL_PATH),
        "sampled_n": int(len(samples)), "evaluated_n": int(len(result_df)),
        "skipped_n": len(skipped),
        "settings": {
            "seed": args.seed,
            "samples_per_class": args.samples_per_class,
            "random_trials": args.random_trials,
            "top_k": args.top_k,
            "min_words": args.min_words,
            "max_words": args.max_words,
            "max_length": args.max_length,
            "batch_size": args.batch_size,
            "max_evals": args.max_evals,
            "bootstrap_resamples": args.bootstrap_resamples,
        },
        "shap_version": shap.__version__,
        "torch_version": torch.__version__,
        "summary": summarize(result_df, args.bootstrap_resamples, args.seed),
        "caveats": [
            "Sampling is balanced by dataset label, with a word-length eligibility filter; not population-representative.",
            "Explanations rank SHAP contributions to softmax probability; evaluation additionally measures logit margins.",
            "Deleting SHAP segments can create out-of-distribution or ungrammatical texts.",
            "Bootstrap intervals resample examples, with fixed random trial averages and a single trained model.",
            "No held-out test data was loaded or evaluated.",
        ],
    }
    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    print(f"\nEvaluated: {len(result_df)} / {len(samples)}; skipped: {len(skipped)}")
    for group, details in metadata["summary"].items():
        print(f"\n{group}: n={details['n']}")
        if not details["n"]:
            continue
        for prefix in ("prob", "margin"):
            shap_mean = details[f"shap_{prefix}_drop"]["mean"]
            random_mean = details[f"random_{prefix}_drop_mean"]["mean"]
            diff = details[f"paired_{prefix}_difference"]
            print(f"  {prefix}: SHAP={shap_mean:.4f}, random={random_mean:.4f}, "
                  f"paired={diff['mean']:.4f}, CI95={diff['bootstrap_ci_95']}, "
                  f"SHAP wins={diff['fraction_positive']:.1%}")
    print(f"\nSaved results to: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()