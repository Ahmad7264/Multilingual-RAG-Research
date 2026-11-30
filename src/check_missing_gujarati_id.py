
from datasets import load_dataset

REPO = "ai4bharat/IndicMSMARCO"
LANGUAGES = ["hi", "gu"]

all_ids = {}

for lang in LANGUAGES:
    print(f"\nLoading {lang}...")

    ds = load_dataset(
        REPO,
        lang,
        split="train",
        streaming=True
    )

    ids = [str(row["query_id"]) for row in ds.take(1000)]

    all_ids[lang] = set(ids)

    print("Records:", len(ids))
    print("Unique IDs:", len(set(ids)))

missing_in_gu = all_ids["hi"] - all_ids["gu"]
missing_in_hi = all_ids["gu"] - all_ids["hi"]

print("\nIDs present in Hindi but missing in Gujarati:")
print(sorted(missing_in_gu))

print("\nIDs present in Gujarati but missing in Hindi:")
print(sorted(missing_in_hi))

print("\nCheck completed.")
