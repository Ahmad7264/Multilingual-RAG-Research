
import numpy as np
import pandas as pd
from pathlib import Path

# =========================================================
# METHOD D: PAIRED CLUSTERED STATISTICAL TESTING
# =========================================================

INPUT = Path("results/metrics/method_d_test_query_level.csv")
OUTPUT = Path("results/metrics/method_d_significance_report.csv")

BOOTSTRAP_ITERATIONS = 5000
PERMUTATION_ITERATIONS = 10000
SEED = 42

METRICS = ["Recall@10", "MRR@10", "nDCG@10"]

COMPARISONS = [
    ("method_d", "dense_only"),
    ("method_d", "fixed_hybrid")
]

SCOPES = ["overall", "same_language", "cross_language"]

rng = np.random.default_rng(SEED)

print("=" * 70)
print("METHOD D: STATISTICAL SIGNIFICANCE TESTING")
print("=" * 70)

# ---------------------------------------------------------
# LOAD AND VALIDATE
# ---------------------------------------------------------

df = pd.read_csv(INPUT)

required = {
    "query_language",
    "document_language",
    "query_id",
    "method",
    *METRICS
}

missing = required - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

expected_methods = {"dense_only", "fixed_hybrid", "method_d"}

if set(df["method"].unique()) != expected_methods:
    raise ValueError("Unexpected method names in input CSV.")

if df.duplicated(
    ["query_language", "document_language", "query_id", "method"]
).any():
    raise ValueError("Duplicate query/method observations found.")

print(f"Total observations: {len(df)}")
print(f"Unique query IDs: {df['query_id'].nunique()}")

# ---------------------------------------------------------
# DEFINE SCOPES
# ---------------------------------------------------------

df["scope"] = np.where(
    df["query_language"] == df["document_language"],
    "same_language",
    "cross_language"
)

# ---------------------------------------------------------
# HOLM CORRECTION
# ---------------------------------------------------------

def holm_adjust(p_values):
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)

    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        (m - np.arange(m)) * sorted_p
    )

    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    adjusted = np.empty(m)
    adjusted[order] = adjusted_sorted

    return adjusted


# ---------------------------------------------------------
# PAIRED CLUSTER BOOTSTRAP + SIGN-FLIP PERMUTATION
# ---------------------------------------------------------

def paired_cluster_tests(a, b):
    """
    a and b contain one averaged value per query_id cluster.
    """

    differences = (
        a.to_numpy(dtype=float) - b.to_numpy(dtype=float)
    )

    n = len(differences)

    if n < 2:
        raise ValueError("Insufficient query clusters.")

    observed = differences.mean()

    # Cluster bootstrap: resample query IDs
    bootstrap_means = np.empty(BOOTSTRAP_ITERATIONS)

    for i in range(BOOTSTRAP_ITERATIONS):
        indices = rng.integers(0, n, size=n)
        bootstrap_means[i] = differences[indices].mean()

    ci_lower, ci_upper = np.percentile(
        bootstrap_means, [2.5, 97.5]
    )

    # Paired sign-flip permutation test
    extreme = 0
    batch_size = 500

    for start in range(
        0, PERMUTATION_ITERATIONS, batch_size
    ):
        current_batch = min(
            batch_size,
            PERMUTATION_ITERATIONS - start
        )

        signs = rng.choice(
            [-1.0, 1.0],
            size=(current_batch, n)
        )

        permuted_means = (
            signs * differences
        ).mean(axis=1)

        extreme += np.sum(
            np.abs(permuted_means) >= abs(observed)
        )

    p_value = (
        extreme + 1
    ) / (
        PERMUTATION_ITERATIONS + 1
    )

    return {
        "query_id_clusters": n,
        "mean_difference": observed,
        "ci_95_lower": ci_lower,
        "ci_95_upper": ci_upper,
        "permutation_p_value": p_value
    }


# ---------------------------------------------------------
# RUN 18 COMPARISONS
# ---------------------------------------------------------

results = []

for scope in SCOPES:

    print(f"\n{'=' * 60}")
    print(f"SCOPE: {scope}")
    print("=" * 60)

    if scope == "overall":
        scoped = df.copy()
    else:
        scoped = df[df["scope"] == scope].copy()

    for metric in METRICS:

        for method_a, method_b in COMPARISONS:

            pivot = scoped.pivot_table(
                index="query_id",
                columns="method",
                values=metric,
                aggfunc="mean"
            )

            pivot = pivot.dropna(
                subset=[method_a, method_b]
            ).sort_index()

            stats = paired_cluster_tests(
                pivot[method_a],
                pivot[method_b]
            )

            record = {
                "scope": scope,
                "method_A": method_a,
                "method_B": method_b,
                "metric": metric,
                **stats
            }

            results.append(record)

            print(
                f"{method_a} vs {method_b} | {metric}: "
                f"difference={stats['mean_difference']:.6f}, "
                f"p={stats['permutation_p_value']:.6f}"
            )


# ---------------------------------------------------------
# APPLY HOLM CORRECTION
# ---------------------------------------------------------

report = pd.DataFrame(results)

report["holm_adjusted_p_value"] = holm_adjust(
    report["permutation_p_value"].to_numpy()
)

report["nominal_significant_0.05"] = (
    report["permutation_p_value"] < 0.05
)

report["holm_significant_0.05"] = (
    report["holm_adjusted_p_value"] < 0.05
)

report["correction_family"] = "All 18 Method D comparisons"

report.to_csv(OUTPUT, index=False)

# ---------------------------------------------------------
# FINAL SUMMARY
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("FINAL STATISTICAL SUMMARY")
print("=" * 70)

print(f"Total comparisons: {len(report)}")

print(
    "Nominally significant:",
    int(report["nominal_significant_0.05"].sum())
)

print(
    "Significant after Holm correction:",
    int(report["holm_significant_0.05"].sum())
)

columns = [
    "scope",
    "method_A",
    "method_B",
    "metric",
    "mean_difference",
    "ci_95_lower",
    "ci_95_upper",
    "permutation_p_value",
    "holm_adjusted_p_value",
    "holm_significant_0.05"
]

print("\nDETAILED RESULTS:")
print(report[columns].round(6).to_string(index=False))

print("\nSaved:", OUTPUT)

print("\n" + "=" * 70)
print("METHOD D STATISTICAL TESTING COMPLETED")
print("=" * 70)
