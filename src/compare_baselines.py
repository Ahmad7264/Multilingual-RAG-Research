
import os
import pandas as pd
import numpy as np

RESULTS_DIR = "results/metrics"

BM25_FILE = os.path.join(
    RESULTS_DIR,
    "bm25_baseline_results.csv"
)

DENSE_FILE = os.path.join(
    RESULTS_DIR,
    "dense_baseline_results.csv"
)

# Load experimental results
bm25 = pd.read_csv(BM25_FILE)
dense = pd.read_csv(DENSE_FILE)

# Identify retrieval setting
def add_retrieval_type(df):
    df = df.copy()

    df["retrieval_type"] = np.where(
        df["query_language"] == df["document_language"],
        "Same-language",
        "Cross-language"
    )

    return df


bm25 = add_retrieval_type(bm25)
dense = add_retrieval_type(dense)

bm25["method"] = "BM25"
dense["method"] = "Multilingual-E5"

# Combine both experiments
combined = pd.concat(
    [bm25, dense],
    ignore_index=True
)

# Save detailed comparison
combined.to_csv(
    os.path.join(
        RESULTS_DIR,
        "baseline_detailed_comparison.csv"
    ),
    index=False
)

# Aggregate metrics
metrics = [
    "Recall@1",
    "Recall@5",
    "Recall@10",
    "MRR@10",
    "nDCG@10"
]

summary = (
    combined
    .groupby(["retrieval_type", "method"])[metrics]
    .mean()
    .reset_index()
)

# Save summary
summary.to_csv(
    os.path.join(
        RESULTS_DIR,
        "baseline_comparison_summary.csv"
    ),
    index=False
)

print("=" * 75)
print("BM25 VS DENSE RETRIEVAL COMPARISON")
print("=" * 75)

for retrieval_type in [
    "Same-language",
    "Cross-language"
]:

    print(f"\n{retrieval_type.upper()} RETRIEVAL")
    print("-" * 75)

    subset = summary[
        summary["retrieval_type"] == retrieval_type
    ]

    print(
        subset.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    if len(subset) == 2:

        bm = subset[
            subset["method"] == "BM25"
        ].iloc[0]

        dense_row = subset[
            subset["method"] == "Multilingual-E5"
        ].iloc[0]

        print("\nDense improvement over BM25:")

        for metric in metrics:

            improvement = (
                dense_row[metric] - bm[metric]
            ) * 100

            print(
                f"{metric}: "
                f"{improvement:+.2f} percentage points"
            )

print("\n" + "=" * 75)
print("COMPARISON COMPLETED")
print("=" * 75)

print("\nSaved files:")
print("1. baseline_detailed_comparison.csv")
print("2. baseline_comparison_summary.csv")
