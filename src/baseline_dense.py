
import os
import numpy as np
import pandas as pd

from sentence_transformers import SentenceTransformer


# ==================================================
# CONFIGURATION
# ==================================================

BASE = "data/processed/indicmsmarco_pilot"
OUTPUT = "results/metrics"

MODEL_NAME = "intfloat/multilingual-e5-small"

LANGUAGES = ["hi", "bn", "te"]

TOP_K = 10
BATCH_SIZE = 16

os.makedirs(OUTPUT, exist_ok=True)


# ==================================================
# LOAD MODEL
# ==================================================

print("=" * 70)
print("MULTILINGUAL DENSE RETRIEVAL BASELINE")
print("=" * 70)

print("\nLoading model:", MODEL_NAME)

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

print("Model loaded successfully")
print("Embedding dimension:", model.get_embedding_dimension())


# ==================================================
# LOAD TEST DATA
# ==================================================

def load_language(lang):

    path = os.path.join(
        BASE,
        f"{lang}.parquet"
    )

    df = pd.read_parquet(path)

    df = df[
        df["split"] == "test"
    ].copy()

    df = df.sort_values(
        "query_id"
    ).reset_index(drop=True)

    return df


data = {}

print("\nLoading test datasets...")

for lang in LANGUAGES:

    data[lang] = load_language(lang)

    print(
        f"{lang}: "
        f"{len(data[lang])} test records"
    )


# ==================================================
# EMBEDDING GENERATION
# ==================================================

def encode_queries(texts):

    prefixed_texts = [
        "query: " + str(text)
        for text in texts
    ]

    embeddings = model.encode(
        prefixed_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


def encode_passages(texts):

    prefixed_texts = [
        "passage: " + str(text)
        for text in texts
    ]

    embeddings = model.encode(
        prefixed_texts,
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return embeddings


# ==================================================
# METRIC CALCULATION
# ==================================================

def calculate_metrics(ranked_ids, relevant_id):

    relevant_id = str(relevant_id)

    ranked_ids = [
        str(x)
        for x in ranked_ids[:TOP_K]
    ]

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
# PRECOMPUTE QUERY EMBEDDINGS
# ==================================================

query_embeddings = {}

print("\nGenerating query embeddings...")

for lang in LANGUAGES:

    print(f"\nEncoding queries: {lang}")

    query_texts = (
        data[lang]["query"]
        .astype(str)
        .tolist()
    )

    query_embeddings[lang] = encode_queries(
        query_texts
    )

    print(
        "Query embedding shape:",
        query_embeddings[lang].shape
    )


# ==================================================
# PRECOMPUTE PASSAGE EMBEDDINGS
# ==================================================

passage_embeddings = {}

print("\nGenerating passage embeddings...")

for lang in LANGUAGES:

    print(f"\nEncoding passages: {lang}")

    passage_texts = (
        data[lang]["passage"]
        .astype(str)
        .tolist()
    )

    passage_embeddings[lang] = encode_passages(
        passage_texts
    )

    print(
        "Passage embedding shape:",
        passage_embeddings[lang].shape
    )


# ==================================================
# CROSS-LANGUAGE DENSE RETRIEVAL
# ==================================================

results = []

print("\n" + "=" * 70)
print("STARTING DENSE RETRIEVAL EVALUATION")
print("=" * 70)

for query_lang in LANGUAGES:

    for doc_lang in LANGUAGES:

        print(
            f"\nEvaluating: "
            f"{query_lang} -> {doc_lang}"
        )

        queries = data[query_lang]

        documents = data[doc_lang]

        q_embeddings = query_embeddings[
            query_lang
        ]

        d_embeddings = passage_embeddings[
            doc_lang
        ]

        document_ids = (
            documents["query_id"]
            .astype(str)
            .tolist()
        )

        # Cosine similarity:
        # Embeddings are L2 normalized,
        # so dot product equals cosine similarity.

        similarity_matrix = (
            q_embeddings @ d_embeddings.T
        )

        query_metrics = []

        for index, (_, query_row) in enumerate(
            queries.iterrows()
        ):

            scores = similarity_matrix[index]

            ranked_indices = np.argsort(
                -scores,
                kind="stable"
            )

            ranked_ids = [
                document_ids[i]
                for i in ranked_indices
            ]

            metrics = calculate_metrics(
                ranked_ids,
                query_row["query_id"]
            )

            query_metrics.append(metrics)

        metrics_df = pd.DataFrame(
            query_metrics
        )

        result = {

            "query_language": query_lang,

            "document_language": doc_lang,

            "queries_evaluated": len(query_metrics),

        }

        for column in metrics_df.columns:

            result[column] = metrics_df[
                column
            ].mean()

        results.append(result)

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


# ==================================================
# SAVE RESULTS
# ==================================================

results_df = pd.DataFrame(results)

output_path = os.path.join(
    OUTPUT,
    "dense_baseline_results.csv"
)

results_df.to_csv(
    output_path,
    index=False
)


# ==================================================
# FINAL REPORT
# ==================================================

print("\n" + "=" * 70)

print("DENSE RETRIEVAL EXPERIMENT COMPLETED")

print("=" * 70)

print(
    results_df.to_string(
        index=False
    )
)

print("\nResults saved:", output_path)

print("\nTotal language combinations:", len(results))

print("Experiment finished successfully.")
