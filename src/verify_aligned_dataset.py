
import pandas as pd
import os

BASE = "data/processed/indicmsmarco_pilot"

LANGUAGES = [
    "as", "bn", "gu", "hi", "kn", "ml", "mr",
    "ne", "or", "pa", "ta", "te", "ur"
]

frames = {}

print("=" * 60)
print("VERIFYING ALIGNED DATASET")
print("=" * 60)

for lang in LANGUAGES:
    path = os.path.join(BASE, f"{lang}.parquet")
    df = pd.read_parquet(path)

    assert len(df) == 999, f"{lang}: Incorrect record count"
    assert df["query_id"].nunique() == 999, f"{lang}: Duplicate IDs"

    frames[lang] = df.set_index("query_id")

    print(f"{lang}: {len(df)} records | 999 unique IDs | OK")

# Verify identical query IDs and split assignments
reference = frames[LANGUAGES[0]][["split"]].sort_index()

for lang in LANGUAGES[1:]:
    current = frames[lang][["split"]].sort_index()

    assert reference.index.equals(current.index), (
        f"Query ID mismatch in {lang}"
    )

    assert reference["split"].equals(current["split"]), (
        f"Split mismatch in {lang}"
    )

print("\nAll languages have identical query IDs and splits.")

# Check split leakage
train_ids = set(reference[reference["split"] == "train"].index)
val_ids = set(reference[reference["split"] == "validation"].index)
test_ids = set(reference[reference["split"] == "test"].index)

assert not (train_ids & val_ids)
assert not (train_ids & test_ids)
assert not (val_ids & test_ids)

print("\nSplit leakage check: PASSED")

# Verify combined dataset
combined = pd.read_parquet(
    os.path.join(BASE, "all_languages.parquet")
)

assert len(combined) == 12987

print("\nCombined records:", len(combined))
print("Languages:", combined["language"].nunique())
print("Training IDs:", len(train_ids))
print("Validation IDs:", len(val_ids))
print("Testing IDs:", len(test_ids))

print("\nDATASET VERIFICATION SUCCESSFUL")
