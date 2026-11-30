
import os
import re
import unicodedata
import hashlib

import pandas as pd
import numpy as np

from rank_bm25 import BM25Okapi


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

BASE = "data/processed/indicmsmarco_pilot"
OUTPUT = "results/metrics"

LANGUAGES = ["hi", "bn", "te"]

TOP_K = 10
SEED = 42

os.makedirs(OUTPUT, exist_ok=True)


# --------------------------------------------------
# TEXT TOKENIZATION
# --------------------------------------------------

def tokenize(text):
    """Unicode-normalized whitespace tokenizer."""

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()

    return re.findall(r"\w+", text, flags=re.UNICODE)


# --------------------------------------------------
# METRIC CALCULATION
# --------------------------------------------------

def calculate_metrics(ranked_ids, relevant_id):

    relevant_id = str(relevant_id)
    ranked_ids = [str(x) for x in ranked_ids[:TOP_K]]

    metrics = {}

    for k in [1, 5, 10]:

        metrics[f"Recall@{k}"] = float(
            relevant_id in ranked_ids[:k]
        )

    if relevant_id in ranked_ids:

        rank = ranked_ids.index(relevant_id) + 1

        metrics["MRR@10"] = 1.0 / rank

        metrics["nDCG@10"] = (
            1.0 / np.log2(rank + 1)
        )

    else:

        metrics["MRR@10"] = 0.0
        metrics["nDCG@10"] = 0.0

    return metrics


# --------------------------------------------------
# LOAD TEST DATA
# --------------------------------------------------

def load_language(lang):

    path = os.path.join(
        BASE,
        f"{lang}.parquet"
    )

    df = pd.read_parquet(path)

    return df[
        df["split"] == "test"
    ].copy()


# --------------------------------------------------
# DETERMINISTIC TIE BREAKING
# --------------------------------------------------

def get_tie_break_scores(query_id, size):

    """
    Generate reproducible tie-breaking values.
    Independent of document ordering.
    """

    seed_text = f"{SEED}_{query_id}"

    seed = int(
        hashlib.sha256(
            seed_text.encode("utf-8")
        ).hexdigest()[:16],
        16
    )

    rng = np.random.default_rng(seed)

    return rng.random(size)


# --------------------------------------------------
# MAIN EXPERIMENT
# --------------------------------------------------

print("=" * 70)
print("BM25 MULTILINGUAL RETRIEVAL BASELINE")
print("=" * 70)

data = {}

for lang in LANGUAGES:

    data[lang] = load_language(lang)

    print(
        f"{lang}: "
        f"{len(data[lang])} test queries/passages"
    )


results = []


# --------------------------------------------------
# EVALUATE ALL LANGUAGE PAIRS
# --------------------------------------------------

for query_lang in LANGUAGES:

    for doc_lang in LANGUAGES:

        print(
            f"\nEvaluating: "
            f"{query_lang} -> {doc_lang}"
        )

        queries = data[query_lang]

        documents = data[doc_lang].copy()

        documents = documents.sort_values(
            "query_id"
        ).reset_index(drop=True)

        # Prepare document corpus
        corpus = [
            tokenize(passage)
            for passage in documents["passage"]
        ]

        bm25 = BM25Okapi(corpus)

        document_ids = (
            documents["query_id"]
            .astype(str)
            .tolist()
        )

        query_metrics = []

        zero_score_queries = 0

        # Evaluate each query
        for _, query_row in queries.iterrows():

            query_id = str(query_row["query_id"])

            query_tokens = tokenize(
                query_row["query"]
            )

            scores = bm25.get_scores(
                query_tokens
            )

            # Count queries having no lexical overlap
            if np.max(scores) <= 0:
                zero_score_queries += 1

            # Reproducible tie-breaking
            tie_break = get_tie_break_scores(
                query_id,
                len(scores)
            )

            ranked_indices = np.lexsort(
                (tie_break, -scores)
            )

            ranked_ids = [
                document_ids[index]
                for index in ranked_indices
            ]

            metrics = calculate_metrics(
                ranked_ids,
                query_id
            )

            query_metrics.append(metrics)

        # Aggregate results
        metrics_df = pd.DataFrame(
            query_metrics
        )

        result = {

            "query_language": query_lang,

            "document_language": doc_lang,

            "queries_evaluated": len(query_metrics),

            "zero_score_queries": zero_score_queries,

            "zero_score_percentage": (
                zero_score_queries /
                len(query_metrics) * 100
            )
        }

        for column in metrics_df.columns:

            result[column] = metrics_df[
                column
            ].mean()

        results.append(result)

        # Display results
        print(
            "Zero-score queries:",
            zero_score_queries
        )

        print(
            "Recall@1:",
            round(result["Recall@1"], 4)
        )

        print(
            "Recall@5:",
            round(result["Recall@5"], 4)
        )

        print(
            "Recall@10:",
            round(result["Recall@10"], 4)
        )

        print(
            "MRR@10:",
            round(result["MRR@10"], 4)
        )

        print(
            "nDCG@10:",
            round(result["nDCG@10"], 4)
        )


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = os.path.join(
    OUTPUT,
    "bm25_baseline_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)


# --------------------------------------------------
# FINAL REPORT
# --------------------------------------------------

print("\n" + "=" * 70)

print("BM25 EXPERIMENT COMPLETED")

print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print("\nResults saved:", output_path)

print("\nAll 9 language combinations evaluated.")

print("\nExperiment finished successfully.")
