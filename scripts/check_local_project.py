"""Read-only local inventory for the Depression XAI repository.

Run from repository root: python scripts/check_local_project.py
Does not open or print text from the dataset.
"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
required = [
    'src/__init__.py',
    'src/prepare_data.py',
    'src/gpu_check.py',
    'src/train_baseline.py',
    'src/train_transformer.py',
    'src/evaluate_faithfulness.py',
    'src/analyze_faithfulness_failures.py',
    'src/evaluate_test.py',
    'models/tfidf_logreg.joblib',
    'models/distilbert_final/config.json',
    'data/processed/train.csv',
    'data/processed/dev.csv',
    'data/processed/test.csv',
]
optional = [
    'src/verify_splits.py',
    'notebooks/01_eda.ipynb',
    'notebooks/02_explainability.ipynb',
    'results/baseline_metrics.json',
    'results/distilbert_metrics.json',
    'results/faithfulness/per_example_results.csv',
    'results/final_test/test_metrics.json',
]
missing = []
print('Repository root:', ROOT)
print('\nRequired working files:')
for relative in required:
    ok = (ROOT / relative).is_file()
    print(f" {'OK' if ok else 'MISSING':<8} {relative}")
    if not ok:
        missing.append(relative)
print('\nOptional, generated, or notebook files:')
for relative in optional:
    print(f" {'FOUND' if (ROOT / relative).is_file() else 'NOT FOUND':<10} {relative}")
print('\nNo dataset content was read or displayed.')
if missing:
    print(f'\n{len(missing)} required file(s) missing. Check the real project layout; do not copy older scripts over current code.')
    sys.exit(1)
print('\nRequired file inventory passed (not an execution or data-provenance test).')
