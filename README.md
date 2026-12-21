# Explaining Depression-Related Language Classifiers

**Shortcut Learning and Attribution Reliability**

This repository contains the implementation and experimental analysis for an NLP research project investigating explainable AI (XAI) in depression-related language classification. We compare traditional machine learning methods with a fine-tuned transformer, examine dataset-level shortcuts, and evaluate whether SHAP explanations identify features that influence model predictions.

The project focuses on **language patterns associated with the dataset's labels**, not clinical diagnosis or mental-health screening.

## Research objectives

Our study addresses three research questions:

1. **Dataset shortcuts:** How much predictive information is contained in superficial characteristics such as text length?
2. **Model robustness:** How do TF-IDF with Logistic Regression and DistilBERT perform on standard and approximately length-matched evaluation sets?
3. **Explanation faithfulness:** Do SHAP-selected text segments affect model predictions more than randomly selected segments, and does this vary by predicted class?

## Dataset

We use the [Mental Health Text Classification Dataset (4-Class)](https://huggingface.co/datasets/ourafla/Mental-Health_Text-Classification_Dataset), retaining the **Normal** and **Depression** categories for binary classification.

| Split | Normal | Depression | Total |
|---|---:|---:|---:|
| Training | 15,208 | 12,128 | 27,336 |
| Validation | 2,684 | 2,140 | 4,824 |
| Test | 248 | 248 | 496 |

Data preparation includes filtering, deduplication, and checks for exact normalized text overlap across splits. The processed splits have no detected exact overlaps. The source corpus merges datasets with differing label definitions, and author-level separation and near-duplicate independence cannot be established from the available records. See [Dataset provenance](docs/DATA_PROVENANCE.md) for details.

Raw and processed datasets are not stored in this repository.

## Methods

### Classification models

- **Majority-class baseline:** Predicts the most common training label.
- **Length-only Logistic Regression:** Uses word count as its only input feature.
- **TF-IDF + Logistic Regression:** Uses word unigrams and bigrams with regularization selected on validation data.
- **DistilBERT:** Fine-tuned `distilbert-base-uncased` for binary sequence classification using a maximum input length of 256 tokens.

### Explainability and robustness

- Text-length analysis and approximately length-matched validation evaluation.
- TF-IDF feature coefficient inspection and vocabulary ablation.
- SHAP Partition Explainer for token-level attribution.
- Illustrative linguistic probes involving negation, recovery, and changes in context.
- SHAP-guided versus random segment deletion, assessed using predicted-class probability and logit-margin changes.
- Failure-case analysis by predicted class.

## Results

### Classification performance

Macro F1 scores:

| Model | Validation | Length-matched validation | Held-out test |
|---|---:|---:|---:|
| Majority-class baseline | 0.3575 | — | — |
| Length-only Logistic Regression | 0.7926 | 0.4984 | — |
| TF-IDF + Logistic Regression | 0.9388 | 0.8618 | 0.8809 |
| DistilBERT | **0.9641** | **0.9201** | **0.9194** |

DistilBERT achieved the highest macro F1 on both validation configurations and on the held-out test set. The length-only baseline also demonstrated that text length is strongly associated with the dataset labels. Length matching changes the subset of examples being evaluated, so its performance effects should not be interpreted as purely causal.

### SHAP attribution faithfulness

On 100 sampled validation examples (50 from each true class), we compared deletion of the two highest positively attributed SHAP segments with deletion of two random eligible segments, averaged over ten random trials per example.

| Metric | SHAP-guided deletion | Random deletion |
|---|---:|---:|
| Mean predicted-class probability drop | 0.1018 | 0.0101 |
| Mean predicted-class logit-margin drop | 1.9353 | 0.1271 |

The **mean paired logit-margin advantage** was **1.8083**, with a **95% bootstrap interval of [1.0821, 2.6052]**. SHAP-guided deletion produced a larger logit-margin drop in **78%** of examples. The effect was stronger for predictions of the Depression class than for predictions of the Normal class.

These findings assess attribution behavior under a specific token-deletion procedure. They do not establish clinical validity or prove that the model understands the meaning of the text.

## Repository structure

```text
configs/                       Experiment configuration
src/
  prepare_data.py              Dataset preparation
  verify_splits.py             Split integrity checks
  gpu_check.py                 CUDA and GPU diagnostics
  train_baseline.py            Majority and TF-IDF baselines
  train_transformer.py         DistilBERT fine-tuning
  evaluate_faithfulness.py     SHAP attribution faithfulness
  analyze_faithfulness_failures.py
  evaluate_test.py             Held-out model evaluation
notebooks/
  01_eda.ipynb                 Exploratory data analysis
  02_explainability.ipynb      SHAP explanations and exploratory tests
scripts/
  check_local_project.py       Project file verification
tests/                         Data preparation tests
docs/                          Provenance and reproducibility documentation
data/                          Locally generated datasets (excluded from Git)
models/                        Locally trained models (excluded from Git)
results/                       Locally generated results (excluded from Git)
requirements.txt
requirements-transformers.txt
README.md
```

## Installation

The project was developed on Windows using **Python 3.12.10**, **PyTorch 2.11.0+cu128**, **SHAP 0.54.1**, and an **NVIDIA GeForce RTX 4060 Laptop GPU (8 GB VRAM)**.

Create and activate a Python virtual environment from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies using the files provided with the repository, and consult [`docs/environment-freeze.txt`](docs/environment-freeze.txt) for the package versions recorded from the experiment environment. A CUDA-compatible PyTorch installation is required for GPU training; see the [official PyTorch installation guide](https://pytorch.org/get-started/locally/).

Verify the environment:

```powershell
python -m pip check
python -m src.gpu_check
```

## Running the experiments

Run commands from the project root with the virtual environment activated.

**Data preparation and validation**

```powershell
python -m src.prepare_data
python -m src.verify_splits
```

**Baseline and transformer training**

```powershell
python -m src.train_baseline
python -m src.train_transformer --epochs 3 --batch-size 8 --max-length 256 --seed 42
```

**SHAP evaluation and failure analysis**

```powershell
python -m src.evaluate_faithfulness --samples-per-class 50 --random-trials 10 --top-k 2 --seed 42
python -m src.analyze_faithfulness_failures
```

**Held-out test evaluation**

```powershell
python -m src.evaluate_test
```

The held-out test set was used for final evaluation after model selection. It should not be used for subsequent hyperparameter tuning. For detailed experiment settings, see [Reproducibility](docs/REPRODUCIBILITY.md).

## Research paper

**Explaining Depression-Related Language Classifiers: Shortcut Learning and Attribution Reliability**

Submitted to the **EACL 2027 Student Research Workshop** on December 5, 2026, as an archival short paper.

The paper presents the experimental methodology, model comparisons, attribution analysis, limitations, and ethical considerations.

## Limitations and responsible use

The labels represent categories in a derived social-media dataset and should not be treated as verified diagnoses. The upstream sources use heterogeneous labeling conventions, and source-level licensing, author-level overlap, and near-duplicate independence are not fully established.

Removing text segments can also produce unnatural inputs, so deletion-based faithfulness estimates are specific to the evaluation procedure. The models and explanations are provided for research purposes only and are **not intended for clinical screening, diagnosis, or individual risk assessment**.

The repository does not distribute raw mental-health posts or trained model weights. Dataset provenance and reproducibility information are documented in the [`docs/`](docs/) directory.
