
from datasets import load_dataset
from itertools import combinations
import pandas as pd
import os

REPO = "ai4bharat/IndicMSMARCO"

LANGUAGES = [
    "as", "bn", "gu", "hi", "kn", "ml", "mr",
    "ne", "or", "pa", "ta", "te", "ur"
]

SAMPLE_SIZE = 1000
os.makedirs("results/metrics", exist_ok=True)

language_ids = {}

for lang in LANGUAGES:
    print(f"\nLoading language: {lang}")

    ds = load_dataset(
        REPO,
        lang,
        split="train",
        streaming=True
    )

    df = pd.DataFrame(list(ds.take(SAMPLE_SIZE)))

    ids = set(df["query_id"].astype(str))
    language_ids[lang] = ids

    print("Records:", len(df))
    print("Unique query IDs:", len(ids))

results = []

for lang1, lang2 in combinations(LANGUAGES, 2):
    ids1 = language_ids[lang1]
    ids2 = language_ids[lang2]

    common = ids1.intersection(ids2)
    union = ids1.union(ids2)

    alignment = len(common) / len(union) * 100 if union else 0

    results.append({
        "language_1": lang1,
        "language_2": lang2,
        "common_ids": len(common),
        "alignment_percentage": round(alignment, 2)
    })

    print(
        f"{lang1} vs {lang2}: "
        f"{len(common)} common IDs, "
        f"{alignment:.2f}% alignment"
    )

report = pd.DataFrame(results)

report.to_csv(
    "results/metrics/all_language_alignment.csv",
    index=False
)

print("\nFinal alignment report:")
print(report.to_string(index=False))

print("\nSaved: results/metrics/all_language_alignment.csv")
