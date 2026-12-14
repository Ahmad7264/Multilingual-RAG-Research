#!/usr/bin/env python3
"""Reproduce the nine exploratory Method D vs adaptive-hybrid tests and
apply Holm correction across the 18 original + 9 exploratory tests.

This script does not rerun retrieval or regenerate the original 18 tests.
It uses saved query-level CSVs and preserves the original 18 p-values,
then computes nine additional paired cluster-bootstrap/sign-flip tests.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["Recall@10", "MRR@10", "nDCG@10"]
JOIN_KEYS = ["query_id", "query_language", "document_language"]
SCOPES = ["overall", "same_language", "cross_language"]
BOOTSTRAP_ITERATIONS = 5_000
PERMUTATION_ITERATIONS = 10_000
RANDOM_SEED = 42
CORRECTION_FAMILY = "All 27 Method D comparisons (18 original + 9 exploratory)"


def holm_adjust(p_values: np.ndarray) -> np.ndarray:
    """Return Holm step-down adjusted p-values in original input order."""
    p_values = np.asarray(p_values, dtype=float)
    if p_values.ndim != 1 or len(p_values) == 0:
        raise ValueError("p_values must be a non-empty one-dimensional array")
    if np.any(~np.isfinite(p_values)) or np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("All p-values must be finite and between 0 and 1")

    m = len(p_values)
    order = np.argsort(p_values, kind="stable")
    sorted_p = p_values[order]
    adjusted_sorted = np.maximum.accumulate((m - np.arange(m)) * sorted_p)
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)
    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def paired_cluster_test(differences: np.ndarray, rng: np.random.Generator) -> dict:
    """Bootstrap and sign-flip tests on one mean difference per query-ID cluster."""
    differences = np.asarray(differences, dtype=float)
    if differences.ndim != 1 or len(differences) < 2:
        raise ValueError("Need at least two query-ID clusters")
    if np.any(~np.isfinite(differences)):
        raise ValueError("Cluster differences contain non-finite values")

    n = len(differences)
    observed = float(differences.mean())

    bootstrap_means = np.empty(BOOTSTRAP_ITERATIONS, dtype=float)
    for i in range(BOOTSTRAP_ITERATIONS):
        indices = rng.integers(0, n, size=n)
        bootstrap_means[i] = differences[indices].mean()
    ci_low, ci_high = np.percentile(bootstrap_means, [2.5, 97.5])

    extreme = 0
    batch_size = 500
    for start in range(0, PERMUTATION_ITERATIONS, batch_size):
        current_batch = min(batch_size, PERMUTATION_ITERATIONS - start)
        signs = rng.choice([-1.0, 1.0], size=(current_batch, n))
        permuted_means = (signs * differences).mean(axis=1)
        extreme += int(np.sum(np.abs(permuted_means) >= abs(observed)))

    # Plus-one correction prevents a zero Monte-Carlo p-value.
    p_value = (extreme + 1) / (PERMUTATION_ITERATIONS + 1)
    return {
        "n_clusters": n,
        "mean_difference": observed,
        "ci_95_lower": float(ci_low),
        "ci_95_upper": float(ci_high),
        "permutation_p_value": float(p_value),
    }


def load_and_validate(method_d_path: Path, adaptive_path: Path, original_18_path: Path):
    d = pd.read_csv(method_d_path)
    a = pd.read_csv(adaptive_path)
    old = pd.read_csv(original_18_path)

    required_d = set(JOIN_KEYS + ["method", "split"] + METRICS)
    required_a = set(JOIN_KEYS + ["method", "retrieval_type"] + METRICS)
    required_old = {
        "scope", "method_A", "method_B", "metric", "query_id_clusters",
        "mean_difference", "ci_95_lower", "ci_95_upper", "permutation_p_value",
    }
    if not required_d.issubset(d.columns):
        raise ValueError(f"Method D CSV is missing: {sorted(required_d - set(d.columns))}")
    if not required_a.issubset(a.columns):
        raise ValueError(f"Adaptive CSV is missing: {sorted(required_a - set(a.columns))}")
    if not required_old.issubset(old.columns):
        raise ValueError(f"Original significance CSV is missing: {sorted(required_old - set(old.columns))}")

    if set(d["method"].unique()) != {"dense_only", "fixed_hybrid", "method_d"}:
        raise ValueError("Unexpected method names in Method D CSV")
    if set(a["method"].unique()) != {"dense_only", "fixed_hybrid", "adaptive_hybrid"}:
        raise ValueError("Unexpected method names in adaptive query-level CSV")
    if not (d["split"] == "test").all():
        raise ValueError("Method D file contains non-test rows")
    if d.duplicated(JOIN_KEYS + ["method"]).any():
        raise ValueError("Duplicate query/language-pair/method records in Method D CSV")
    if a.duplicated(JOIN_KEYS + ["method"]).any():
        raise ValueError("Duplicate query/language-pair/method records in adaptive CSV")
    if len(old) != 18:
        raise ValueError(f"Expected 18 original tests, found {len(old)}")

    return d, a, old


def build_report(method_d_path: Path, adaptive_path: Path,
                 original_18_path: Path, output_path: Path) -> pd.DataFrame:
    d, a, old = load_and_validate(method_d_path, adaptive_path, original_18_path)

    d_only = d.loc[d["method"] == "method_d", JOIN_KEYS + METRICS].copy()
    a_only = a.loc[a["method"] == "adaptive_hybrid", JOIN_KEYS + METRICS].copy()
    joined = d_only.merge(
        a_only, on=JOIN_KEYS, suffixes=("_D", "_adaptive"), validate="one_to_one"
    )
    if len(joined) != 1_350 or joined["query_id"].nunique() != 150:
        raise ValueError(
            "Expected 1,350 matched language-pair observations over 150 query-ID clusters; "
            f"got {len(joined)} rows and {joined['query_id'].nunique()} IDs"
        )

    rng = np.random.default_rng(RANDOM_SEED)
    added_rows = []
    for scope in SCOPES:
        if scope == "overall":
            scoped = joined.copy()
        elif scope == "same_language":
            scoped = joined[joined["query_language"] == joined["document_language"]].copy()
        else:
            scoped = joined[joined["query_language"] != joined["document_language"]].copy()

        for metric in METRICS:
            pivot = scoped.pivot_table(
                index="query_id",
                values=[f"{metric}_D", f"{metric}_adaptive"],
                aggfunc="mean",
            ).sort_index()
            differences = (
                pivot[f"{metric}_D"] - pivot[f"{metric}_adaptive"]
            ).to_numpy(dtype=float)
            stats = paired_cluster_test(differences, rng)
            added_rows.append({
                "scope": scope,
                "method_A": "method_d",
                "method_B": "adaptive_hybrid",
                "metric": metric,
                **stats,
                "comparison_status": "exploratory_addition_after_initial_18_tests",
            })

    old_rows = pd.DataFrame({
        "scope": old["scope"],
        "method_A": old["method_A"],
        "method_B": old["method_B"],
        "metric": old["metric"],
        "n_clusters": old["query_id_clusters"],
        "mean_difference": old["mean_difference"],
        "ci_95_lower": old["ci_95_lower"],
        "ci_95_upper": old["ci_95_upper"],
        "permutation_p_value": old["permutation_p_value"],
        "comparison_status": "originally_specified_comparison",
    })
    added = pd.DataFrame(added_rows)
    combined = pd.concat([old_rows, added], ignore_index=True)
    if len(combined) != 27:
        raise AssertionError(f"Expected 27 combined comparisons, got {len(combined)}")

    combined["holm_adjusted_p_value"] = holm_adjust(
        combined["permutation_p_value"].to_numpy(dtype=float)
    )
    combined["holm_significant_0.05"] = combined["holm_adjusted_p_value"] < 0.05
    combined["correction_family"] = CORRECTION_FAMILY
    combined = combined.sort_values(
        ["scope", "metric", "method_B"],
        key=lambda s: s.map({"overall": 0, "same_language": 1, "cross_language": 2})
        if s.name == "scope" else s,
    ).reset_index(drop=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_path, index=False, float_format="%.9f")

    print(f"Matched rows: {len(joined)} across {joined['query_id'].nunique()} query IDs")
    print(f"Comparisons: {len(combined)} (18 original + 9 exploratory)")
    print(f"Nominal p < 0.05: {(combined['permutation_p_value'] < 0.05).sum()}")
    print(f"Holm-adjusted p < 0.05: {combined['holm_significant_0.05'].sum()}")
    print(f"Saved: {output_path}")
    return combined


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method-d", type=Path, required=True,
                        help="method_d_test_query_level.csv")
    parser.add_argument("--adaptive", type=Path, required=True,
                        help="statistical_query_level_results.csv")
    parser.add_argument("--original-18", type=Path, required=True,
                        help="method_d_significance_report.csv")
    parser.add_argument("--output", type=Path, default=Path("SNCS_Online_Resource_1_Statistical_Comparisons.csv"))
    args = parser.parse_args()
    build_report(args.method_d, args.adaptive, args.original_18, args.output)


if __name__ == "__main__":
    main()