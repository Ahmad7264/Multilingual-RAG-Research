
import os
import pandas as pd

DATA_DIR = "data/raw/indicquest"
OUTPUT_DIR = "results/metrics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

results = []

for filename in sorted(os.listdir(DATA_DIR)):
    if not filename.lower().endswith(".csv"):
        continue

    if filename.lower() == "manipuri.csv":
        continue

    language = filename.replace(".csv", "")
    df = pd.read_csv(
        os.path.join(DATA_DIR, filename),
        encoding="utf-8-sig"
    )

    # Find all rows belonging to repeated questions
    q = df["Question"].fillna("").astype(str).str.strip()
    duplicate_rows = df[q.duplicated(keep=False)]

    # Check whether complete QA records are duplicates
    exact_duplicate_count = int(
        df.duplicated(
            subset=["Question", "Answer", "Domain"]
        ).sum()
    )

    results.append({
        "language": language,
        "duplicate_question_rows": len(duplicate_rows),
        "duplicate_question_groups": int(
            q[ q.duplicated(keep=False) ].nunique()
        ),
        "exact_duplicate_qa_rows": exact_duplicate_count,
        "duplicate_answers": (
            duplicate_rows["Answer"].nunique()
            if len(duplicate_rows) else 0
        )
    })

    if len(duplicate_rows):
        print(f"\n--- {language} ---")
        print(duplicate_rows.to_string(index=False))

report = pd.DataFrame(results)
report.to_csv(
    os.path.join(OUTPUT_DIR, "duplicate_inspection_all_languages.csv"),
    index=False
)

print("\n========== DUPLICATE INSPECTION SUMMARY ==========")
print(report.to_string(index=False))
print("\nTotal exact duplicate QA rows:",
      report["exact_duplicate_qa_rows"].sum())
print("\nSaved duplicate inspection report.")
