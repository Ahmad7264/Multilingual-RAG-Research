
import os
import pandas as pd
from huggingface_hub import list_repo_files, hf_hub_download

# Dataset configuration
REPO = "l3cube-pune/IndicQuest-v2"
OUTPUT = "data/raw/indicquest"

LANGUAGES = [
    "english",
    "assamese",
    "bengali",
    "dogri",
    "gujarati",
    "hindi",
    "kannada",
    "konkani",
    "maithili",
    "malayalam",
    "marathi",
    "meitei",
    "nepali",
    "odia",
    "punjabi",
    "sanskrit",
    "sindhi",
    "tamil",
    "telugu",
    "urdu"
]

os.makedirs(OUTPUT, exist_ok=True)
os.makedirs("results/metrics", exist_ok=True)

print("Fetching dataset file list...")

repo_files = list_repo_files(
    repo_id=REPO,
    repo_type="dataset"
)

# Match CSV filenames without case sensitivity
csv_files = {
    os.path.basename(f).lower(): f
    for f in repo_files
    if f.lower().endswith(".csv")
}

statistics = []
errors = []

for lang in LANGUAGES:
    filename = f"{lang}.csv"

    # Meitei may also be named Manipuri in some releases
    alternatives = [filename]
    if lang == "meitei":
        alternatives.append("manipuri.csv")

    actual_filename = next(
        (csv_files[name] for name in alternatives if name in csv_files),
        None
    )

    if actual_filename is None:
        print(f"File not found: {lang}")
        errors.append(lang)
        continue

    try:
        print(f"\nDownloading: {lang}")

        downloaded = hf_hub_download(
            repo_id=REPO,
            filename=actual_filename,
            repo_type="dataset",
            local_dir=OUTPUT
        )

        df = pd.read_csv(downloaded)

        print("Rows:", len(df))
        print("Columns:", df.columns.tolist())
        print(df.head(2))

        # Save normalized copy
        output_file = os.path.join(
            OUTPUT, f"{lang}.csv"
        )
        df.to_csv(output_file, index=False, encoding="utf-8-sig")

        statistics.append({
            "dataset": "IndicQuest-v2",
            "language": lang,
            "records": len(df),
            "columns": ",".join(df.columns),
            "source_file": actual_filename
        })

    except Exception as e:
        print(f"ERROR downloading {lang}: {e}")
        errors.append(lang)

# Save dataset statistics
stats_df = pd.DataFrame(statistics)

stats_df.to_csv(
    "results/metrics/indicquest_statistics.csv",
    index=False
)

print("\n========== DOWNLOAD SUMMARY ==========")
print(stats_df.to_string(index=False))

print("\nTotal downloaded records:", stats_df["records"].sum())
print("Languages downloaded:", len(stats_df))
print("Failed/missing languages:", errors)

print("\nStatistics saved successfully.")
