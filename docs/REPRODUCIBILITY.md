# Reproducibility and artifact verification

## Confirm the exact local implementation

The project was developed iteratively; the initial starter package does **not** contain every final edit. The current working files on `D:\depression_xai_starter` are the source of truth. Do not replace them with older starter copies.

Check the following file presence:

```powershell
python scripts/check_local_project.py
```

Then export environment versions from the activated, already-working venv:

```powershell
python --version
python -m pip check
python -m pip freeze > docs\environment-freeze.txt
python -c "import torch, transformers, shap; print(torch.__version__, transformers.__version__, shap.__version__, torch.cuda.is_available())"
```

Before committing the freeze file, inspect it for local paths, editable private repositories, or authentication tokens.

## Expected experimental artifacts (local, not tracked by default)

- `data/processed/train.csv`, `dev.csv`, `test.csv`
- `models/tfidf_logreg.joblib`
- `models/distilbert_final/` (model + tokenizer)
- `results/baseline_metrics.json`
- `results/distilbert_metrics.json`
- `results/faithfulness/per_example_results.csv`
- `results/faithfulness/summary.json` (check exact name in your code)
- `results/faithfulness/failure_analysis/failure_summary.json`
- `results/final_test/test_metrics.json` and `test_predictions.csv`

Generated result locations may differ between starter revisions. Inspect each script before making claims that all outputs are present.

## Fixed study configurations

- Train and dev selected without test-set tuning.
- TF–IDF + LR: unigrams/bigrams, max_features=20,000, min_df=2, sublinear_tf, C selected from {0.1, 1, 10} by dev macro F1; selected C=10.
- DistilBERT: 3 epochs, batch size 8, 256-token truncation, learning rate 2e-5, FP16, seed 42; best checkpoint selected by dev macro F1.
- Length-matched dev: bin edges 0, 10, 20, 40, 80, 160, 320, infinity; within-bin per-class subsampling, seed 42; 1,628 total.
- SHAP: 100 dev examples, 50 from each true class, 5–80 whitespace-delimited words, top-two positively attributed segments, 10 random deletion trials, predicted-class logit-margin primary measure, seed 42.
- The held-out test was evaluated once after development decisions were finalized.

## Study outputs are not a clean-room reproduction claim

The reported scores came from the actual user environment. This documentation kit cannot test or regenerate private local CSVs, weight files, notebook executions, or final modified training scripts. **Before labeling the repository reproducible, perform a source-level consistency check and verify output JSON values against the manuscript.** Do not repeatedly tune against the held-out test split.

## Notebook hygiene

Clear Jupyter cell outputs if they include raw social-media posts or identifiers. Retain notebooks with executable cells and document the expected kernel and relative working directory. Save only aggregate, non-identifying figures deliberately approved for release.
