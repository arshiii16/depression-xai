"""Analyze where SHAP-guided deletion fails relative to random deletion.

Run from the project root:
    python -m src.analyze_faithfulness_failures

Reads existing validation-only faithfulness outputs; does not run inference,
load the test split, or export raw user-generated texts.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / "results" / "faithfulness" / "per_example_results.csv"
OUTPUT = ROOT / "results" / "faithfulness" / "failure_analysis"

REQUIRED = [
    "source_index", "true_label", "predicted_label", "correct", "word_count",
    "original_prob", "original_margin", "top_segments", "shap_margin_drop",
    "random_margin_drop_mean", "paired_margin_difference", "shap_prob_drop",
    "random_prob_drop_mean", "paired_prob_difference",
]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--near-tie-threshold", type=float, default=0.1,
                        help="Absolute paired logit-margin difference considered near tie")
    parser.add_argument("--top-n", type=int, default=10)
    return parser.parse_args()


def interval(values: np.ndarray, rng: np.random.Generator, repetitions: int):
    if values.size == 0:
        return None
    # Resample examples, not repeated deletion trials.
    means = np.empty(repetitions)
    for i in range(repetitions):
        means[i] = rng.choice(values, size=len(values), replace=True).mean()
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def describe(part: pd.DataFrame, rng, bootstrap):
    values = part["paired_margin_difference"].to_numpy(dtype=float)
    if not len(part):
        return {"n": 0}
    return {
        "n": int(len(part)),
        "shap_win_fraction": float((values > 0).mean()),
        "random_win_fraction": float((values < 0).mean()),
        "mean_paired_margin_difference": float(values.mean()),
        "median_paired_margin_difference": float(np.median(values)),
        "paired_margin_mean_ci95": interval(values, rng, bootstrap),
        "mean_shap_margin_drop": float(part["shap_margin_drop"].mean()),
        "mean_random_margin_drop": float(part["random_margin_drop_mean"].mean()),
        "mean_paired_probability_difference": float(part["paired_prob_difference"].mean()),
        "median_word_count": float(part["word_count"].median()),
        "mean_original_confidence": float(part["original_prob"].mean()),
        "prediction_accuracy_in_sample": float(part["correct"].mean()),
    }


def main():
    args = parse_args()
    if args.bootstrap < 1 or args.near_tie_threshold < 0 or args.top_n < 1:
        raise ValueError("Invalid command line settings")
    df = pd.read_csv(args.input)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns: {missing}. Use the final 100-example results file.")
    if df["source_index"].duplicated().any():
        raise ValueError("Repeated source_index values found; expected one row per example")
    numeric = ["paired_margin_difference", "paired_prob_difference", "shap_margin_drop",
               "random_margin_drop_mean", "word_count", "original_prob"]
    if not np.isfinite(df[numeric].to_numpy(dtype=float)).all():
        raise ValueError("Nonfinite numeric results found")

    threshold = args.near_tie_threshold
    df["outcome"] = np.select(
        [df["paired_margin_difference"] < -threshold,
         df["paired_margin_difference"] > threshold],
        ["random_better", "shap_better"], default="near_tie",
    )
    df["predicted_class_name"] = df["predicted_label"].map({0:"Normal", 1:"Depression"})
    df["error_type"] = np.where(df["correct"].astype(int) == 1, "correct", "misclassified")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    groups = {"overall": describe(df, rng, args.bootstrap)}
    for label, name in [(0, "predicted_normal"), (1, "predicted_depression")]:
        part = df[df["predicted_label"] == label]
        groups[name] = describe(part, rng, args.bootstrap)
        for outcome in ("random_better", "near_tie", "shap_better"):
            groups[f"{name}_{outcome}"] = describe(part[part["outcome"] == outcome], rng, args.bootstrap)

    counts = pd.crosstab(df["predicted_class_name"], df["outcome"])
    counts = counts.reindex(index=["Normal", "Depression"],
                           columns=["random_better", "near_tie", "shap_better"],
                           fill_value=0)
    counts.to_csv(args.output_dir / "outcome_counts.csv")

    # These output rows contain identifiers, labels, and attributions, not raw text.
    cols = ["source_index", "true_label", "predicted_label", "correct", "word_count",
            "original_prob", "original_margin", "top_segments", "shap_margin_drop",
            "random_margin_drop_mean", "paired_margin_difference", "shap_prob_drop",
            "random_prob_drop_mean", "paired_prob_difference", "outcome"]
    df[cols].sort_values("paired_margin_difference").to_csv(
        args.output_dir / "ranked_cases.csv", index=False)
    failures = df[df["paired_margin_difference"] < 0].sort_values("paired_margin_difference")
    failures[cols].to_csv(args.output_dir / "random_better_cases.csv", index=False)
    df.nsmallest(args.top_n, "paired_margin_difference")[cols].to_csv(
        args.output_dir / "worst_cases.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = ["#b65b5b", "#999999", "#39856b"]
    counts.plot(kind="bar", stacked=True, ax=ax, color=colors, width=0.65)
    ax.set_title("SHAP versus random deletion by predicted class")
    ax.set_ylabel("Validation examples")
    ax.set_xlabel("Predicted class")
    ax.tick_params(axis="x", rotation=0)
    ax.legend(title=f"Outcome (|difference| <= {threshold:g} is near tie)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "outcome_by_class.png", dpi=220)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 5))
    for label, name in [(0, "Normal"), (1, "Depression")]:
        subset = df[df["predicted_label"] == label]
        ax.scatter(subset["word_count"], subset["paired_margin_difference"],
                   alpha=0.7, label=name)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.axhline(threshold, color="gray", linestyle="--", linewidth=0.7)
    ax.axhline(-threshold, color="gray", linestyle="--", linewidth=0.7)
    ax.set_title("Faithfulness advantage versus text length")
    ax.set_xlabel("Word count")
    ax.set_ylabel("SHAP drop minus mean random drop (logit margin)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.output_dir / "paired_difference_vs_length.png", dpi=220)
    plt.close(fig)

    summary = {
        "input_file": str(args.input),
        "analysis_method": "Descriptive failure-case analysis of validation-only SHAP deletion outcomes",
        "near_tie_threshold": threshold,
        "outcome_counts": counts.to_dict(orient="index"),
        "groups": groups,
        "limitations": [
            "A positive paired difference measures perturbation impact, not semantic correctness.",
            "Deletion creates unnatural texts and SHAP segmentation can include subwords.",
            "Random deletion averages are based on ten fixed trials; bootstrap resamples examples only.",
            "The input sample was length-filtered and balanced by true label.",
            "Results are descriptive; no causal claim that a single feature caused a failure.",
            "Raw Reddit posts are not exported. Review selected source indices locally if needed.",
        ],
    }
    (args.output_dir / "failure_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nOUTCOMES BY PREDICTED CLASS")
    print(counts.to_string())
    print(f"\nOverall paired logit-margin mean: {groups['overall']['mean_paired_margin_difference']:.4f}")
    print("Overall bootstrap 95% CI:", groups["overall"]["paired_margin_mean_ci95"])
    print("\nWORST CASES (no raw texts exported)")
    print(df.nsmallest(args.top_n, "paired_margin_difference")[[
        "source_index", "predicted_class_name", "correct", "word_count",
        "top_segments", "paired_margin_difference"
    ]].to_string(index=False))
    print(f"\nFiles saved in: {args.output_dir}")


if __name__ == "__main__":
    main()