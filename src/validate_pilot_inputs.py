"""Validate the three-language IndicMSMARCO pilot Parquet inputs.

Run from the repository root:
    python src/validate_pilot_inputs.py
"""
from pathlib import Path

import pandas as pd

DATA_DIR = Path("data/processed/indicmsmarco_pilot")
LANGUAGES = ["hi", "bn", "te"]
EXPECTED_SPLITS = {"train": 699, "validation": 150, "test": 150}
REQUIRED_COLUMNS = {
    "query_id", "query", "passage", "language", "split",
    "is_selected", "relevance_score",
}

frames = {}
for lang in LANGUAGES:
    path = DATA_DIR / f"{lang}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Missing input file: {path}")

    df = pd.read_parquet(path)
    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(f"{lang}: missing columns {sorted(missing)}")
    if len(df) != 999:
        raise ValueError(f"{lang}: expected 999 rows, found {len(df)}")
    if df["query_id"].isna().any():
        raise ValueError(f"{lang}: null query_id found")

    df = df.copy()
    df["query_id"] = df["query_id"].astype(str)
    if df["query_id"].duplicated().any():
        raise ValueError(f"{lang}: duplicate query_id found")
    if set(df["language"].astype(str).unique()) != {lang}:
        raise ValueError(f"{lang}: unexpected language field values")
    if df[list(REQUIRED_COLUMNS)].isna().any().any():
        raise ValueError(f"{lang}: null value found in a required field")
    if not df["is_selected"].astype(bool).all():
        raise ValueError(f"{lang}: unexpected unselected records in the uploaded pilot file")
    if not (pd.to_numeric(df["relevance_score"], errors="coerce") == 1.0).all():
        raise ValueError(f"{lang}: relevance_score is not uniformly 1.0")

    split_counts = df["split"].value_counts().to_dict()
    if split_counts != EXPECTED_SPLITS:
        raise ValueError(f"{lang}: split distribution mismatch: {split_counts}")

    frames[lang] = df.set_index("query_id").sort_index()
    print(
        f"{lang}: {len(df)} rows; split counts={split_counts}; "
        f"unique IDs={df['query_id'].nunique()}"
    )

reference = frames[LANGUAGES[0]]
for lang in LANGUAGES[1:]:
    current = frames[lang]
    if not reference.index.equals(current.index):
        raise ValueError(f"{lang}: query IDs do not match Hindi")
    if not reference["split"].equals(current["split"]):
        raise ValueError(f"{lang}: split assignments do not match Hindi")

split_sets = {
    name: set(reference[reference["split"] == name].index)
    for name in EXPECTED_SPLITS
}
for a, b in [
    ("train", "validation"),
    ("train", "test"),
    ("validation", "test"),
]:
    if split_sets[a] & split_sets[b]:
        raise ValueError(f"Split leakage detected between {a} and {b}")

print("\nPASS: all three input files have matching query IDs and split assignments.")
print("PASS: train/validation/test partitions are disjoint.")
print(
    "Note: the source rows are selected positives; this check does not create "
    "missing negative relevance judgments."
)
