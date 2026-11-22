"""Download source CSVs separately, filter, audit and create conservative exact-deduplicated splits.

Not a substitute for source-provenance, near-duplicate or author-disjoint audits.
"""
from __future__ import annotations
import hashlib
import json
import re
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'
OUT = ROOT / 'data' / 'processed'
RESULTS = ROOT / 'results'
REPO = 'ourafla/Mental-Health_Text-Classification_Dataset'
FILES = {'train': 'mental_heath_unbanlanced.csv', 'test': 'mental_health_combined_test.csv'}
LABELS = {'Normal': 0, 'Depression': 1}


def text_key(s: str) -> str:
    return re.sub(r'\s+', ' ', str(s)).strip().casefold()


def audit_and_split(train_raw: pd.DataFrame, test_raw: pd.DataFrame, seed: int = 42):
    report = {'dataset': REPO, 'seed': seed, 'limitations': [
        'Source and author IDs not present in text/status columns; author-level leakage unverified',
        'Exact-normalized deduplication does not capture paraphrases or near duplicates',
        'Depression/Normal labels are non-clinical heuristic categories',
        'Originating-source licensing and class provenance must be verified',
        'Original test distribution is balanced by construction and not representative of prevalence',
    ]}

    def clean(df, name):
        if not {'text', 'status'}.issubset(df.columns):
            raise ValueError(f'{name}: expected text and status; got {list(df.columns)}')
        report[f'{name}_all_classes'] = df['status'].value_counts(dropna=False).astype(int).to_dict()
        x = df.loc[df['status'].isin(LABELS), ['text', 'status']].dropna().copy()
        x['text'] = x['text'].astype(str).str.strip()
        x = x[x['text'].str.len() > 0].copy()
        x['key'] = x['text'].map(text_key)
        x['label'] = x['status'].map(LABELS).astype(int)
        report[f'{name}_before_dedup'] = len(x)
        conflicts = x.groupby('key')['label'].nunique()
        conflicting = set(conflicts[conflicts > 1].index)
        report[f'{name}_conflicting_unique_texts'] = len(conflicting)
        x = x.loc[~x['key'].isin(conflicting)].drop_duplicates('key').copy()
        report[f'{name}_after_dedup'] = len(x)
        return x

    tr = clean(train_raw, 'source_train')
    te = clean(test_raw, 'source_test')
    overlap = set(tr['key']) & set(te['key'])
    report['cross_split_exact_overlap_unique_texts'] = len(overlap)
    # Preserve the designated held-out test rows, remove overlapping train rows.
    tr = tr.loc[~tr['key'].isin(overlap)].copy()
    if len(tr) == 0 or len(te) == 0 or tr['label'].nunique() != 2 or te['label'].nunique() != 2:
        raise ValueError('Insufficient two-class samples after cleaning')
    train, dev = train_test_split(tr, test_size=0.15, stratify=tr['label'], random_state=seed)
    result = {}
    for name, df in [('train', train), ('dev', dev), ('test', te)]:
        df = df[['text', 'label']].reset_index(drop=True)
        report[f'{name}_n'] = len(df)
        report[f'{name}_class_counts'] = {str(k): int(v) for k, v in df['label'].value_counts().items()}
        result[name] = df
    return result, report


def main():
    from huggingface_hub import hf_hub_download
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frames = {}
    for name, filename in FILES.items():
        cached = RAW / filename
        if not cached.exists():
            downloaded = hf_hub_download(repo_id=REPO, repo_type='dataset', filename=filename)
            cached.write_bytes(Path(downloaded).read_bytes())
        frames[name] = pd.read_csv(cached)
    splits, audit = audit_and_split(frames['train'], frames['test'])
    audit['raw_sha256'] = {name: hashlib.sha256((RAW / f).read_bytes()).hexdigest() for name, f in FILES.items()}
    for name, frame in splits.items():
        frame.to_csv(OUT / f'{name}.csv', index=False)
    (RESULTS / 'data_audit.json').write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf8')
    print(json.dumps(audit, indent=2, ensure_ascii=False))
    print('\nReview docs/dataset_validation.md before interpreting results.')

if __name__ == '__main__':
    main()
