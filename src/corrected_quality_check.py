
import os
import pandas as pd

DATA_DIR = "data/raw/indicquest"
OUTPUT_DIR = "results/metrics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

reports = []

for filename in sorted(os.listdir(DATA_DIR)):
    if not filename.lower().endswith(".csv"):
        continue

    # Manipuri.csv is an exact duplicate of meitei.csv.
    # Keep the canonical Meitei file in the report.
    if filename.lower() == "manipuri.csv":
        continue

    path = os.path.join(DATA_DIR, filename)
    df = pd.read_csv(path, encoding="utf-8-sig")

    q = df["Question"].fillna("").astype(str).str.strip()
    a = df["Answer"].fillna("").astype(str).str.strip()

    reports.append({
        "language": filename.replace(".csv", ""),
        "records": len(df),
        "missing_questions": int(df["Question"].isna().sum()),
        "missing_answers": int(df["Answer"].isna().sum()),
        "empty_questions": int(q.eq("").sum()),
        "empty_answers": int(a.eq("").sum()),
        "duplicate_questions": int(q.duplicated().sum()),
        "unique_questions": int(q.nunique()),
        "columns": ", ".join(df.columns)
    })

report = pd.DataFrame(reports)

report.to_csv(
    os.path.join(OUTPUT_DIR, "corrected_dataset_quality_report.csv"),
    index=False
)

print("\n========== CORRECTED DATASET AUDIT ==========")
print(report.to_string(index=False))
print("\nUnique languages:", len(report))
print("Total records:", report["records"].sum())
print("Total duplicate questions:", report["duplicate_questions"].sum())
print("Total missing questions:", report["missing_questions"].sum())
print("Total missing answers:", report["missing_answers"].sum())
print("\nSaved: results/metrics/corrected_dataset_quality_report.csv")
