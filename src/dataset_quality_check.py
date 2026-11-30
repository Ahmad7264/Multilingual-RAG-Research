
import os
import pandas as pd

DATA_DIR = "data/raw/indicquest"
OUTPUT_DIR = "results/metrics"

os.makedirs(OUTPUT_DIR, exist_ok=True)

reports = []
language_data = {}

for filename in sorted(os.listdir(DATA_DIR)):
    if not filename.lower().endswith(".csv"):
        continue

    language = filename.replace(".csv", "")

    try:
        df = pd.read_csv(
            os.path.join(DATA_DIR, filename),
            encoding="utf-8-sig"
        )

        language_data[language] = df

        # Normalize column names for checking
        column_map = {
            col.lower().strip(): col for col in df.columns
        }

        question_col = column_map.get("question")
        answer_col = column_map.get("answer")

        missing_questions = (
            int(df[question_col].isna().sum())
            if question_col else None
        )
        missing_answers = (
            int(df[answer_col].isna().sum())
            if answer_col else None
        )

        empty_questions = (
            int(df[question_col].fillna("").astype(str).str.strip().eq("").sum())
            if question_col else None
        )
        empty_answers = (
            int(df[answer_col].fillna("").astype(str).str.strip().eq("").sum())
            if answer_col else None
        )

        duplicate_questions = (
            int(df[question_col].dropna().duplicated().sum())
            if question_col else None
        )

        reports.append({
            "language": language,
            "total_rows": len(df),
            "total_columns": len(df.columns),
            "columns": ", ".join(df.columns),
            "missing_questions": missing_questions,
            "missing_answers": missing_answers,
            "empty_questions": empty_questions,
            "empty_answers": empty_answers,
            "duplicate_questions": duplicate_questions,
            "question_column_found": question_col is not None,
            "answer_column_found": answer_col is not None
        })

        print(
            f"{language}: {len(df)} rows | "
            f"Missing Q: {missing_questions} | "
            f"Missing A: {missing_answers} | "
            f"Duplicate Q: {duplicate_questions}"
        )

    except Exception as error:
        print(f"ERROR in {filename}: {error}")

# Save language-wise report
report_df = pd.DataFrame(reports)
report_path = os.path.join(
    OUTPUT_DIR, "dataset_quality_report.csv"
)
report_df.to_csv(report_path, index=False)

# Check whether all languages have equal row counts
row_counts = {
    lang: len(df) for lang, df in language_data.items()
}

alignment = (
    len(set(row_counts.values())) <= 1
    if row_counts else False
)

print("\n========== QUALITY AUDIT SUMMARY ==========")
print("Languages inspected:", len(language_data))
print("Total records:", sum(row_counts.values()))
print("Equal row counts across languages:", alignment)
print("Rows per language:", row_counts)
print("Report saved:", report_path)

if len(language_data) == 20 and alignment:
    print("\nAll 20 language files have equal row counts.")
else:
    print("\nWARNING: Check language coverage and row alignment.")

print("\nDataset quality audit completed.")
