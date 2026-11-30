
from datasets import load_dataset
from collections import Counter
import pandas as pd
import os

REPO = "ai4bharat/IndicMSMARCO"
LANGUAGES = ["hi", "bn", "te"]
SAMPLE_SIZE = 1000

os.makedirs("results/metrics", exist_ok=True)

reports = []

for lang in LANGUAGES:
    print("\n" + "=" * 60)
    print("AUDITING:", lang)
    print("=" * 60)

    ds = load_dataset(
        REPO,
        lang,
        split="train",
        streaming=True
    )

    records = list(ds.take(SAMPLE_SIZE))
    df = pd.DataFrame(records)

    print("Records inspected:", len(df))
    print("Columns:", list(df.columns))

    print("\nUnique queries:", df["query"].nunique())
    print("Unique passages:", df["passage"].nunique())

    print("\nRelevance score distribution:")
    print(df["relevance_score"].value_counts(dropna=False))

    print("\nSelected distribution:")
    print(df["is_selected"].value_counts(dropna=False))

    print("\nQuery type distribution:")
    print(df["query_type"].value_counts(dropna=False))

    print("\nMissing values:")
    print(df.isna().sum())

    print("\nEmpty query:", (df["query"].fillna("").str.strip() == "").sum())
    print("Empty passage:", (df["passage"].fillna("").str.strip() == "").sum())

    query_counts = df.groupby("query_id").size()

    print("\nPassages per query:")
    print(query_counts.describe())

    print("Queries having multiple passages:",
          (query_counts > 1).sum())

    print("Queries having only one passage:",
          (query_counts == 1).sum())

    reports.append({
        "language": lang,
        "records": len(df),
        "unique_queries": df["query"].nunique(),
        "unique_passages": df["passage"].nunique(),
        "unique_query_ids": df["query_id"].nunique(),
        "multiple_passage_queries": int((query_counts > 1).sum()),
        "single_passage_queries": int((query_counts == 1).sum()),
        "missing_passage_ids": int(df["passage_id"].isna().sum()),
        "selected_true": int((df["is_selected"] == True).sum()),
        "selected_false": int((df["is_selected"] == False).sum())
    })

    print("\nAudit completed for:", lang)

report_df = pd.DataFrame(reports)
report_df.to_csv(
    "results/metrics/indicmsmarco_audit.csv",
    index=False
)

print("\n" + "=" * 60)
print("FINAL AUDIT REPORT")
print("=" * 60)
print(report_df.to_string(index=False))
print("\nSaved: results/metrics/indicmsmarco_audit.csv")
