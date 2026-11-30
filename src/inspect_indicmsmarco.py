
from datasets import (
    get_dataset_split_names,
    load_dataset
)
from itertools import islice

REPO = "ai4bharat/IndicMSMARCO"

LANGUAGES = ["hi", "bn", "te"]

for lang in LANGUAGES:

    print("\n" + "=" * 60)
    print("LANGUAGE:", lang)
    print("=" * 60)

    try:
        splits = get_dataset_split_names(
            REPO,
            config_name=lang
        )

        print("Available splits:", splits)

        for split in splits:

            print("\nInspecting split:", split)

            dataset = load_dataset(
                REPO,
                lang,
                split=split,
                streaming=True
            )

            samples = list(
                islice(iter(dataset), 2)
            )

            print("Columns:", dataset.column_names)

            for index, sample in enumerate(samples):
                print(f"\nSample {index + 1}:")
                for key, value in sample.items():
                    print(f"{key}: {str(value)[:500]}")

    except Exception as error:
        print("ERROR:", repr(error))

print("\nIndicMSMARCO inspection completed.")
