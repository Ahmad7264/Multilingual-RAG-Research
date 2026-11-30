
import os
import pandas as pd

RAW_DIR = "data/raw/indicquest"
CLEAN_DIR = "data/processed/indicquest_clean"
REPORT_DIR = "results/metrics"

os.makedirs(CLEAN_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

summary = []

for filename in sorted(os.listdir(RAW_DIR)):
    if not filename.lower().endswith(".csv"):
        continue

    # Exclude redundant duplicate alias file
    if filename.lower() == "manipuri.csv":
        continue

    language = filename.replace(".csv", "")

    input_path = os.path.join(RAW_DIR, filename)
    output_path = os.path.join(CLEAN_DIR, filename)

    df = pd.read_csv(input_path, encoding="utf-8-sig")

    original_count = len(df)

    # Remove exact duplicate QA records only
    clean_df = df.drop_duplicates(
        subset=["Question", "Answer", "Domain"],
        keep="first"
    ).copy()

    removed_count = original_count - len(clean_df)

    clean_df.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    summary.append({
        "language": language,
        "original_records": original_count,
        "clean_records": len(clean_df),
        "removed_exact_duplicates": removed_count
    })

    print(
        f"{language}: {original_count} -> {len(clean_df)} "
        f"(removed {removed_count})"
    )

report = pd.DataFrame(summary)

report.to_csv(
    os.path.join(REPORT_DIR, "clean_dataset_summary.csv"),
    index=False
)

print("\n========== CLEAN DATASET SUMMARY ==========")
print(report.to_string(index=False))
print("\nTotal languages:", len(report))
print("Original records:", report["original_records"].sum())
print("Clean records:", report["clean_records"].sum())
print("Removed exact duplicates:",
      report["removed_exact_duplicates"].sum())

print("\nClean dataset saved at:", CLEAN_DIR)
