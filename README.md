# Explaining Depression-Related Language Classifiers

**Research-only NLP project. Not a clinical diagnostic, screening, or individual risk-assessment system.**

This repository accompanies *Explaining Depression-Related Language Classifiers: Shortcut Learning and Attribution Reliability*, an NLP course project examining dataset shortcuts, conventional and transformer-based classification, and the perturbation-based faithfulness of SHAP explanations.

## Research questions

1. How predictive are superficial corpus characteristics, especially text length?
2. How do TF–IDF + Logistic Regression and fine-tuned DistilBERT perform on the original and approximately length-matched development sets?
3. Do SHAP-selected segments affect the model's prediction more than randomly selected segments, and does the result differ by predicted class?

Labels describe **dataset-defined Depression and Normal language categories**, not medical diagnoses. The corpus combines heterogeneous upstream datasets, and author-level separation and upstream redistribution permissions have not been fully verified. See [Dataset provenance](docs/DATA_PROVENANCE.md).

## Main reported results

| Model | Development macro F1 | Length-matched development macro F1 | Held-out test macro F1 |
|---|---:|---:|---:|
| Majority-class | 0.3575 | Not measured | Not measured |
| Length-only LR | 0.7926 | 0.4984 | Not measured |
| TF–IDF + Logistic Regression | 0.9388 | 0.8618 | 0.8809 |
| DistilBERT | 0.9641 | 0.9201 | 0.9194 |

In a stratified **100-example development-set** SHAP deletion study (50 sampled from each true label; 51 predicted Normal and 49 predicted Depression), top-two SHAP-segment deletion produced a mean predicted-class logit-margin drop of **1.9353**, compared with **0.1271** for ten random deletion trials per example. The mean paired advantage was **1.8083** (95% percentile bootstrap interval **[1.0821, 2.6052]**), with positive paired differences for **78%** of evaluated examples. These are conditional, perturbation-based results, not evidence of semantic understanding or clinical validity.

**These numbers are transcribed from completed local experiments and the manuscript.** Verify them against your local `results/` files before publishing; they have not been reproduced in this distribution.

## Project layout

```text
src/
  prepare_data.py                  # data download, preprocessing, splits
  verify_splits.py                 # processed-split overlap check (if present)
  gpu_check.py
  train_baseline.py                # majority and TF–IDF + LR
  train_transformer.py             # DistilBERT fine-tuning
  evaluate_faithfulness.py        # SHAP vs random deletion (dev only)
  analyze_faithfulness_failures.py
  evaluate_test.py                # frozen, one-time test evaluation
notebooks/
  01_eda.ipynb
  02_explainability.ipynb
data/raw/                         # generated locally; not tracked
 data/processed/                  # generated locally; not tracked
models/                            # generated locally; not tracked
results/                           # generated locally; not tracked by default
paper/                             # optional approved, anonymized conference LaTeX source
configs/ docs/ tests/
```

Some scripts originated from the starter archive and were later modified during experiments. **Use your latest working local versions, never overwrite them with the original starter code.** Not every file in this layout will necessarily exist until you copy it from your completed local project.

## Setup (Windows, PowerShell)

The reference run used **Python 3.12.10**, **PyTorch 2.11.0+cu128**, a CUDA-enabled **NVIDIA RTX 4060 Laptop GPU (8 GiB)** and SHAP 0.54.1. Other Python dependencies should be recorded from the *working environment*; do not substitute speculative versions.

```powershell
cd D:\depression_xai_starter
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

For a new environment, install packages using the version snapshot captured from the original working environment (see `docs/REPRODUCIBILITY.md`). The appropriate PyTorch wheel must match the machine's supported CUDA configuration; see <https://pytorch.org/get-started/locally/>.

For an **existing** functioning environment, do **not** reinstall packages just to create the repository. Instead export a dependency snapshot:

```powershell
python -m pip freeze > docs\environment-freeze.txt
python -m pip check
python -m src.gpu_check
```

Inspect `environment-freeze.txt` for any private package indexes, local paths, or credentials before committing it.

## Commands to reproduce (do not rerun the held-out test casually)

From the project root with `(.venv)` active:

```powershell
python -m src.prepare_data
python -m src.verify_splits
python -m src.train_baseline
python -m src.train_transformer --epochs 3 --batch-size 8 --max-length 256 --seed 42
python -m src.evaluate_faithfulness --samples-per-class 50 --random-trials 10 --top-k 2 --seed 42
python -m src.analyze_faithfulness_failures
```

`src.verify_splits` is optional if not included in the finalized repository. Confirm the actual CLI of each script against its source before claiming a clean-room reproduction. DistilBERT training used `distilbert-base-uncased`, learning rate 2e-5, FP16, and best checkpoint selected on development macro F1.

The frozen one-time held-out test evaluation has **already been performed**. Its entrypoint is `python -m src.evaluate_test`; do not use the test output to tune models or repeatedly refine the paper.

The SHAP evaluation uses the **development split**, excludes raw text from exported result files, and can yield unnatural text after segment deletion. For exact inputs, splits, seeds, and sample IDs, use the local experiment artifacts and [reproducibility notes](docs/REPRODUCIBILITY.md).

## Responsible data and publishing

- **Do not commit** downloaded raw or processed text, model weights, full per-example text predictions, notebook outputs containing sensitive posts, credentials, or virtual environments.
- Cite the [derived dataset](https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset) and its referenced original sources. Verify reuse permissions independently; a license on the merged release does not establish rights over each upstream source.
- Do not claim clinical diagnostic efficacy or author-independent generalization.
- Disclose AI assistance in accordance with the course and venue policies; the manuscript already includes an AI-tool-use section that should be reviewed for accuracy.

## Paper and authorship

The companion manuscript uses ACL review formatting. For conference peer review, **do not place author-identifying information** in the anonymous manuscript or inadvertently disclose identities through repository links or metadata. A non-anonymous course submission can be prepared separately.

Before making the repository public, complete the [release checklist](docs/RELEASE_CHECKLIST.md). The paper's reported numbers must be checked against the final artifact manifests. The course team must all be able to explain the research, and contributions must be represented truthfully.
