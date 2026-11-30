
from datasets import load_dataset
import pandas as pd
import numpy as np
import os

REPO = "ai4bharat/IndicMSMARCO"

LANGUAGES = [
    "as", "bn", "gu", "hi", "kn", "ml", "mr",
    "ne", "or", "pa", "ta", "te", "ur"
]

SAMPLE_SIZE = 1000
SEED = 42

OUTPUT_DIR = "data/processed/indicmsmarco_pilot"
os.makedirs(OUTPUT_DIR, exist_ok=True)

language_frames = {}

print("=" * 60)
print("BUILDING ALIGNED MULTILINGUAL DATASET")
print("=" * 60)

# Step 1: Load the first 1000 records per language
for lang in LANGUAGES:
    print(f"\nLoading {lang}...")

    ds = load_dataset(
        REPO,
        lang,
        split="train",
        streaming=True
    )

    df = pd.DataFrame(list(ds.take(SAMPLE_SIZE)))

    df["query_id"] = df["query_id"].astype(str)
    df["language"] = lang

    language_frames[lang] = df

    print("Records:", len(df))

# Step 2: Find common query IDs across all languages
common_ids = set(
    language_frames[LANGUAGES[0]]["query_id"]
)

for lang in LANGUAGES[1:]:
    common_ids &= set(language_frames[lang]["query_id"])

common_ids = sorted(common_ids)

print("\nCommon aligned query IDs:", len(common_ids))

if not common_ids:
    raise ValueError("No common query IDs found.")

# Step 3: Create one shared split assignment
rng = np.random.default_rng(SEED)
shuffled_ids = np.array(common_ids, dtype=object)
rng.shuffle(shuffled_ids)

n = len(shuffled_ids)
train_end = int(n * 0.70)
validation_end = int(n * 0.85)

split_map = {}

for qid in shuffled_ids[:train_end]:
    split_map[qid] = "train"

for qid in shuffled_ids[train_end:validation_end]:
    split_map[qid] = "validation"

for qid in shuffled_ids[validation_end:]:
    split_map[qid] = "test"

manifest = pd.DataFrame([
    {"query_id": qid, "split": split_map[qid]}
    for qid in common_ids
])

manifest.to_csv(
    os.path.join(OUTPUT_DIR, "split_manifest.csv"),
    index=False
)

# Step 4: Filter and save every language using the same split
all_frames = []

for lang in LANGUAGES:
    df = language_frames[lang]

    aligned = df[df["query_id"].isin(common_ids)].copy()
    aligned["split"] = aligned["query_id"].map(split_map)

    aligned = aligned.sort_values("query_id")

    output_file = os.path.join(
        OUTPUT_DIR,
        f"{lang}.parquet"
    )

    aligned.to_parquet(output_file, index=False)

    all_frames.append(aligned)

    print(
        f"{lang}: {len(aligned)} records | "
        f"Train: {(aligned['split'] == 'train').sum()} | "
        f"Validation: {(aligned['split'] == 'validation').sum()} | "
        f"Test: {(aligned['split'] == 'test').sum()}"
    )

# Step 5: Save combined dataset
combined = pd.concat(all_frames, ignore_index=True)

combined.to_parquet(
    os.path.join(OUTPUT_DIR, "all_languages.parquet"),
    index=False
)

# Step 6: Save summary
summary = (
    combined.groupby(["language", "split"])
    .size()
    .reset_index(name="records")
)

summary.to_csv(
    os.path.join(OUTPUT_DIR, "dataset_summary.csv"),
    index=False
)

print("\n" + "=" * 60)
print("DATASET CONSTRUCTION COMPLETED")
print("=" * 60)

print("Languages:", len(LANGUAGES))
print("Aligned query IDs:", len(common_ids))
print("Total multilingual records:", len(combined))
print("\nSplit distribution:")
print(manifest["split"].value_counts())

print("\nOutput directory:", OUTPUT_DIR)
print("Saved files:")
print(os.listdir(OUTPUT_DIR))
