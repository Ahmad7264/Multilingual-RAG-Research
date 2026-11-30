
from datasets import load_from_disk, get_dataset_config_names
import os

print("========== LOCAL INDIC-RAG SAMPLE ==========")

base = "data/processed/indicrag_sample"

for lang in ["en", "hi", "mai", "bn", "te"]:
    path = os.path.join(base, lang)

    if not os.path.exists(path):
        print("Missing local sample:", lang)
        continue

    ds = load_from_disk(path)

    print(f"\nLanguage: {lang}")
    print("Records:", len(ds))
    print("Columns:", ds.column_names)

    for field in ["question", "paragraph", "wiki_id"]:
        if field in ds.column_names:
            missing = sum(
                1 for value in ds[field]
                if value is None or not str(value).strip()
            )
            print(f"Missing {field}: {missing}")

    print("Example:", ds[0])

print("\n========== INDICMSMARCO CONFIGURATIONS ==========")

try:
    repo = "ai4bharat/IndicMSMARCO"
    configs = get_dataset_config_names(repo)

    print("Available configurations:")
    for config in configs:
        print(config)

except Exception as error:
    print("Dataset inspection error:", error)
