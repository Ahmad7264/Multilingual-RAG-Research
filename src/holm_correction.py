
import pandas as pd
import numpy as np
from pathlib import Path

INPUT_FILE = Path("results/metrics/statistical_significance_report.csv")
OUTPUT_FILE = Path("results/metrics/statistical_significance_holm_corrected.csv")

ALPHA = 0.05

print("=" * 65)
print("HOLM-BONFERRONI MULTIPLE COMPARISON CORRECTION")
print("=" * 65)

df = pd.read_csv(INPUT_FILE)

required_columns = [
    "method_A",
    "method_B",
    "metric",
    "query_id_clusters",
    "mean_difference_A_minus_B",
    "ci_95_lower",
    "ci_95_upper",
    "permutation_p_value",
    "scope"
]

missing = [c for c in required_columns if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["permutation_p_value"] = pd.to_numeric(
    df["permutation_p_value"], errors="raise"
)

if df["permutation_p_value"].isna().any():
    raise ValueError("Missing p-values found.")

if not df["permutation_p_value"].between(0, 1).all():
    raise ValueError("P-values must be between 0 and 1.")

# Apply Holm correction across all 27 comparisons.
p_values = df["permutation_p_value"].to_numpy()
m = len(p_values)

order = np.argsort(p_values)
sorted_p = p_values[order]

adjusted_sorted = np.maximum.accumulate(
    (m - np.arange(m)) * sorted_p
)
adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

adjusted_p = np.empty(m)
adjusted_p[order] = adjusted_sorted

df["holm_adjusted_p_value"] = adjusted_p
df["nominal_significant_0.05"] = (
    df["permutation_p_value"] < ALPHA
)
df["holm_significant_0.05"] = (
    df["holm_adjusted_p_value"] < ALPHA
)

df["correction_family"] = "All statistical comparisons"
df["number_of_tests_in_family"] = m

df.to_csv(OUTPUT_FILE, index=False)

print(f"\nTotal comparisons: {m}")
print(f"Significant before correction: "
      f"{df['nominal_significant_0.05'].sum()}")
print(f"Significant after Holm correction: "
      f"{df['holm_significant_0.05'].sum()}")

print("\nCORRECTED RESULTS")
print("-" * 65)

display_columns = [
    "method_A",
    "method_B",
    "metric",
    "scope",
    "permutation_p_value",
    "holm_adjusted_p_value",
    "holm_significant_0.05"
]

print(df[display_columns].to_string(index=False))

print("\nResults saved to:")
print(OUTPUT_FILE)

print("\n" + "=" * 65)
print("HOLM CORRECTION COMPLETED")
print("=" * 65)
