
import os
import re
import unicodedata
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer
from rank_bm25 import BM25Okapi


# ==================================================
# CONFIGURATION
# ==================================================

BASE = "data/processed/indicmsmarco_pilot"
OUTPUT = "results/metrics"

MODEL_NAME = "intfloat/multilingual-e5-small"

LANGUAGES = ["hi", "bn", "te"]

GAMMA_VALUES = [
    0.1, 0.2, 0.3, 0.4, 0.5,
    0.6, 0.7, 0.8, 0.9
]

BATCH_SIZE = 16
TOP_K = 10

os.makedirs(OUTPUT, exist_ok=True)


# ==================================================
# TOKENIZATION
# ==================================================

def tokenize(text):
    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()
    return re.findall(r"\w+", text, flags=re.UNICODE)


# ==================================================
# LOAD DATA
# ==================================================

def load_data(language, split):

    path = os.path.join(
        BASE,
        f"{language}.parquet"
    )

    df = pd.read_parquet(path)

    return (
        df[df["split"] == split]
        .copy()
        .sort_values("query_id")
        .reset_index(drop=True)
    )


# ==================================================
# NORMALIZATION
# ==================================================

def minmax_normalize(scores):

    scores = np.asarray(scores, dtype=float)

    minimum = scores.min()
    maximum = scores.max()

    if maximum - minimum < 1e-12:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


# ==================================================
# METRICS
# ==================================================

def calculate_metrics(ranked_ids, relevant_id):

    ranked_ids = [
        str(x) for x in ranked_ids[:TOP_K]
    ]

    relevant_id = str(relevant_id)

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


# ==================================================
# QUERY LEXICAL COVERAGE
# ==================================================

def calculate_lexical_coverage(query, vocabulary):

    tokens = set(tokenize(query))

    if not tokens:
        return 0.0

    matched = tokens.intersection(vocabulary)

    return len(matched) / len(tokens)


# ==================================================
# EMBEDDINGS
# ==================================================

def encode_queries(model, texts):

    texts = [
        "query: " + str(x)
        for x in texts
    ]

    return model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


def encode_passages(model, texts):

    texts = [
        "passage: " + str(x)
        for x in texts
    ]

    return model.encode(
        texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True
    )


# ==================================================
# PREPARE RETRIEVAL DATA
# ==================================================

print("=" * 70)
print("LANGUAGE-AWARE HYBRID RETRIEVAL EXPERIMENT")
print("=" * 70)

print("\nLoading multilingual E5 model...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

print("Model loaded.")

prepared = {}

for split in ["validation", "test"]:

    prepared[split] = {}

    for lang in LANGUAGES:

        print(f"\nPreparing {lang} - {split}")

        df = load_data(lang, split)

        texts = df["passage"].astype(str).tolist()

        tokens = [
            tokenize(text) for text in texts
        ]

        bm25 = BM25Okapi(tokens)

        vocabulary = set()

        for document_tokens in tokens:
            vocabulary.update(document_tokens)

        embeddings = encode_passages(
            model,
            texts
        )

        prepared[split][lang] = {
            "df": df,
            "bm25": bm25,
            "vocabulary": vocabulary,
            "embeddings": embeddings,
            "document_ids": (
                df["query_id"].astype(str).tolist()
            )
        }

        print(
            "Documents:",
            len(df),
            "| Embeddings:",
            embeddings.shape
        )


# ==================================================
# EVALUATION FUNCTION
# ==================================================

def evaluate_pair(
    query_lang,
    doc_lang,
    split,
    gamma,
    method
):

    queries = load_data(query_lang, split)

    query_embeddings = encode_queries(
        model,
        queries["query"].astype(str).tolist()
    )

    corpus = prepared[split][doc_lang]

    dense_embeddings = corpus["embeddings"]

    bm25 = corpus["bm25"]

    vocabulary = corpus["vocabulary"]

    document_ids = corpus["document_ids"]

    query_results = []

    for index, (_, query_row) in enumerate(
        queries.iterrows()
    ):

        query = str(query_row["query"])

        query_id = str(query_row["query_id"])

        # Dense similarity
        dense_scores = (
            query_embeddings[index]
            @ dense_embeddings.T
        )

        # Sparse BM25 similarity
        bm25_scores = bm25.get_scores(
            tokenize(query)
        )

        # Normalize both score distributions
        dense_normalized = minmax_normalize(
            dense_scores
        )

        sparse_normalized = minmax_normalize(
            bm25_scores
        )

        # Calculate query-specific lexical coverage
        coverage = calculate_lexical_coverage(
            query,
            vocabulary
        )

        # Select sparse retrieval weight
        if method == "fixed_hybrid":

            sparse_weight = gamma

        elif method == "adaptive_hybrid":

            sparse_weight = gamma * coverage

        else:

            sparse_weight = 0.0

        dense_weight = 1.0 - sparse_weight

        # Hybrid score
        final_scores = (
            dense_weight * dense_normalized
            + sparse_weight * sparse_normalized
        )

        ranked_indices = np.argsort(
            -final_scores,
            kind="stable"
        )

        ranked_ids = [
            document_ids[i]
            for i in ranked_indices
        ]

        metrics = calculate_metrics(
            ranked_ids,
            query_id
        )

        metrics["lexical_coverage"] = coverage

        metrics["sparse_weight"] = sparse_weight

        query_results.append(metrics)

    return pd.DataFrame(query_results)


# ==================================================
# VALIDATION: TUNE GAMMA
# ==================================================

print("\n" + "=" * 70)
print("VALIDATION: TUNING HYBRID WEIGHTS")
print("=" * 70)

validation_results = []

for method in [
    "fixed_hybrid",
    "adaptive_hybrid"
]:

    for gamma in GAMMA_VALUES:

        all_metrics = []

        for query_lang in LANGUAGES:

            for doc_lang in LANGUAGES:

                result = evaluate_pair(
                    query_lang,
                    doc_lang,
                    "validation",
                    gamma,
                    method
                )

                result["query_language"] = query_lang
                result["document_language"] = doc_lang

                all_metrics.append(result)

        combined = pd.concat(
            all_metrics,
            ignore_index=True
        )

        validation_results.append({
            "method": method,
            "gamma": gamma,
            "MRR@10": combined["MRR@10"].mean(),
            "Recall@10": combined["Recall@10"].mean(),
            "nDCG@10": combined["nDCG@10"].mean()
        })

        print(
            method,
            "| gamma:", gamma,
            "| MRR@10:",
            round(combined["MRR@10"].mean(), 4)
        )


validation_df = pd.DataFrame(validation_results)

validation_df.to_csv(
    os.path.join(
        OUTPUT,
        "hybrid_validation_tuning.csv"
    ),
    index=False
)


# Select gamma using validation MRR
best_gammas = {}

for method in [
    "fixed_hybrid",
    "adaptive_hybrid"
]:

    subset = validation_df[
        validation_df["method"] == method
    ]

    best_row = subset.sort_values(
        ["MRR@10", "gamma"],
        ascending=[False, True]
    ).iloc[0]

    best_gammas[method] = float(
        best_row["gamma"]
    )

    print(
        "\nBest",
        method,
        "gamma:",
        best_gammas[method]
    )


# ==================================================
# FINAL TEST EVALUATION
# ==================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

test_results = []

for query_lang in LANGUAGES:

    for doc_lang in LANGUAGES:

        for method in [
            "dense_only",
            "fixed_hybrid",
            "adaptive_hybrid"
        ]:

            gamma = best_gammas.get(
                method,
                0.0
            )

            result = evaluate_pair(
                query_lang,
                doc_lang,
                "test",
                gamma,
                method
            )

            summary = {
                "query_language": query_lang,
                "document_language": doc_lang,
                "method": method,
                "gamma": gamma,
                "queries_evaluated": len(result),
                "average_lexical_coverage": (
                    result["lexical_coverage"].mean()
                ),
                "average_sparse_weight": (
                    result["sparse_weight"].mean()
                )
            }

            for metric in [
                "Recall@1",
                "Recall@5",
                "Recall@10",
                "MRR@10",
                "nDCG@10"
            ]:

                summary[metric] = result[
                    metric
                ].mean()

            test_results.append(summary)

            print(
                f"\n{query_lang} -> {doc_lang}"
                f" | {method}"
                f" | Recall@10: "
                f"{summary['Recall@10']:.4f}"
                f" | MRR@10: "
                f"{summary['MRR@10']:.4f}"
            )


# ==================================================
# SAVE FINAL RESULTS
# ==================================================

final_df = pd.DataFrame(test_results)

output_path = os.path.join(
    OUTPUT,
    "hybrid_retrieval_results.csv"
)

final_df.to_csv(
    output_path,
    index=False
)

# Aggregate by retrieval method
aggregate = (
    final_df
    .groupby("method")[
        [
            "Recall@1",
            "Recall@5",
            "Recall@10",
            "MRR@10",
            "nDCG@10"
        ]
    ]
    .mean()
    .reset_index()
)

aggregate.to_csv(
    os.path.join(
        OUTPUT,
        "hybrid_retrieval_summary.csv"
    ),
    index=False
)


# ==================================================
# FINAL REPORT
# ==================================================

print("\n" + "=" * 70)
print("HYBRID RETRIEVAL EXPERIMENT COMPLETED")
print("=" * 70)

print("\nSelected gamma values:")
print(best_gammas)

print("\nAggregate test results:")
print(
    aggregate.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nSaved:")
print("1. hybrid_validation_tuning.csv")
print("2. hybrid_retrieval_results.csv")
print("3. hybrid_retrieval_summary.csv")

print("\nExperiment finished successfully.")
