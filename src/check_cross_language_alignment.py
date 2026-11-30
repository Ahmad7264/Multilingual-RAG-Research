
from datasets import load_dataset
import pandas as pd
import os

REPO = "ai4bharat/IndicMSMARCO"
LANGUAGES = ["hi", "bn", "te"]
SAMPLE_SIZE = 2000

os.makedirs("results/metrics", exist_ok=True)

language_data = {}

for lang in LANGUAGES:
    print(f"\nLoading {lang}...")

    ds = load_dataset(
        REPO,
        lang,
        split="train",
        streaming=True
    )

    df = pd.DataFrame(list(ds.take(SAMPLE_SIZE)))

    language_data[lang] = df

    print("Records:", len(df))
    print("Unique query IDs:", df["query_id"].nunique())

# Compare query IDs across languages
for i, lang1 in enumerate(LANGUAGES):
    for lang2 in LANGUAGES[i + 1:]:
        ids1 = set(language_data[lang1]["query_id"])
        ids2 = set(language_data[lang2]["query_id"])

        common = ids1.intersection(ids2)

        print(f"\n{lang1} vs {lang2}")
        print("Common query IDs:", len(common))

        if common:
            common_id = next(iter(common))

            row1 = language_data[lang1][
                language_data[lang1]["query_id"] == common_id
            ].iloc[0]

            row2 = language_data[lang2][
                language_data[lang2]["query_id"] == common_id
            ].iloc[0]

            print("\nExample aligned records:")
            print(f"{lang1} query:", row1["query"])
            print(f"{lang2} query:", row2["query"])
            print(f"{lang1} passage:", row1["passage"][:250])
            print(f"{lang2} passage:", row2["passage"][:250])

print("\nCross-language alignment check completed.")
