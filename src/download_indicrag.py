
import os
import json
from itertools import islice

from datasets import load_dataset, Dataset

REPO = "ai4bharat/Indic-Rag-Suite"

LANGUAGES = ["en", "hi", "mai", "bn", "te"]
SAMPLE_SIZE = 1000

OUTPUT_DIR = "data/processed/indicrag_sample"
REPORT_DIR = "results/metrics"

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

statistics = []

# Keep only fields needed for retrieval research.
REQUIRED_FIELDS = [
    "question",
    "answer",
    "paragraph",
    "title",
    "wiki_id",
    "url",
    "language",
    "source_lang"
]

for lang in LANGUAGES:
    print(f"\nProcessing language: {lang}")

    try:
        stream = load_dataset(
            REPO,
            lang,
            split="train",
            streaming=True
        )

        rows = list(islice(iter(stream), SAMPLE_SIZE))

        if not rows:
            print("No records found:", lang)
            continue

        available_fields = list(rows[0].keys())

        selected_rows = [
            {
                field: row.get(field)
                for field in REQUIRED_FIELDS
                if field in available_fields
            }
            for row in rows
        ]

        ds = Dataset.from_list(selected_rows)

        save_path = os.path.join(OUTPUT_DIR, lang)
        ds.save_to_disk(save_path)

        missing_paragraphs = sum(
            1 for row in selected_rows
            if not str(row.get("paragraph") or "").strip()
        )

        missing_questions = sum(
            1 for row in selected_rows
            if not str(row.get("question") or "").strip()
        )

        missing_answers = sum(
            1 for row in selected_rows
            if not str(row.get("answer") or "").strip()
        )

        statistics.append({
            "language": lang,
            "sample_records": len(selected_rows),
            "missing_questions": missing_questions,
            "missing_answers": missing_answers,
            "missing_paragraphs": missing_paragraphs,
            "fields": ",".join(ds.column_names)
        })

        print("Records saved:", len(ds))
        print("Fields:", ds.column_names)
        print("Missing paragraphs:", missing_paragraphs)
        print("Example question:", selected_rows[0].get("question"))
        print("Example paragraph:",
              str(selected_rows[0].get("paragraph"))[:300])

    except Exception as error:
        print(f"ERROR in {lang}: {error}")

report_path = os.path.join(
    REPORT_DIR,
    "indicrag_sample_statistics.csv"
)

with open(report_path, "w", encoding="utf-8") as f:
    import csv

    if statistics:
        writer = csv.DictWriter(
            f,
            fieldnames=statistics[0].keys()
        )
        writer.writeheader()
        writer.writerows(statistics)

print("\n========== INDIC-RAG SAMPLE SUMMARY ==========")
print("Languages downloaded:", len(statistics))
print("Total records:", sum(
    item["sample_records"] for item in statistics
))
print("Statistics saved:", report_path)
