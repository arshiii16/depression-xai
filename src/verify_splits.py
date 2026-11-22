from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "processed"

def normalize(text):
    return " ".join(str(text).split()).casefold()

splits = {}

for name in ("train", "dev", "test"):
    df = pd.read_csv(DATA / f"{name}.csv")
    df["key"] = df["text"].map(normalize)
    splits[name] = df

    print(f"{name}: {len(df)} samples")
    print(f"  Duplicates: {df['key'].duplicated().sum()}")
    print(f"  Missing values: {df[['text', 'label']].isna().sum().sum()}")

for left, right in (
    ("train", "dev"),
    ("train", "test"),
    ("dev", "test"),
):
    overlap = set(splits[left]["key"]) & set(splits[right]["key"])
    print(f"{left} / {right} overlap: {len(overlap)}")