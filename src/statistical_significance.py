
import os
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

GAMMA_FIXED = 0.2
GAMMA_ADAPTIVE = 0.2

BATCH_SIZE = 16
BOOTSTRAP_ITERATIONS = 5000
PERMUTATION_ITERATIONS = 10000
SEED = 42

METRICS = ["Recall@10", "MRR@10", "nDCG@10"]

os.makedirs(OUTPUT, exist_ok=True)

rng = np.random.default_rng(SEED)


# ==================================================
# FUNCTIONS
# ==================================================

def tokenize(text):
    import re
    import unicodedata

    text = unicodedata.normalize("NFKC", str(text))
    text = text.casefold()

    return re.findall(r"\w+", text, flags=re.UNICODE)


def minmax_normalize(scores):

    scores = np.asarray(scores, dtype=float)

    minimum = scores.min()
    maximum = scores.max()

    if maximum - minimum < 1e-12:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


def lexical_coverage(query, vocabulary):

    tokens = set(tokenize(query))

    if not tokens:
        return 0.0

    return len(tokens.intersection(vocabulary)) / len(tokens)


def calculate_metrics(ranked_ids, relevant_id):

    ranked_ids = [
        str(x) for x in ranked_ids[:10]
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


def load_split(lang):

    path = os.path.join(BASE, f"{lang}.parquet")

    df = pd.read_parquet(path)

    return (
        df[df["split"] == "test"]
        .copy()
        .sort_values("query_id")
        .reset_index(drop=True)
    )


# ==================================================
# LOAD MODEL AND DATA
# ==================================================

print("=" * 70)
print("STATISTICAL SIGNIFICANCE TESTING")
print("=" * 70)

print("\nLoading multilingual E5...")

model = SentenceTransformer(
    MODEL_NAME,
    device="cpu"
)

data = {}

for lang in LANGUAGES:

    data[lang] = load_split(lang)

    print(
        f"{lang}: {len(data[lang])} test records"
    )


# ==================================================
# PRECOMPUTE EMBEDDINGS AND BM25
# ==================================================

prepared = {}

for lang in LANGUAGES:

    print(f"\nPreparing document corpus: {lang}")

    df = data[lang]

    passages = df["passage"].astype(str).tolist()

    tokenized = [
        tokenize(text) for text in passages
    ]

    bm25 = BM25Okapi(tokenized)

    vocabulary = set()

    for tokens in tokenized:
        vocabulary.update(tokens)

    passage_embeddings = model.encode(
        ["passage: " + text for text in passages],
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    prepared[lang] = {
        "df": df,
        "bm25": bm25,
        "vocabulary": vocabulary,
        "embeddings": passage_embeddings,
        "ids": df["query_id"].astype(str).tolist()
    }


# ==================================================
# QUERY-LEVEL EVALUATION
# ==================================================

records = []

print("\nStarting query-level evaluation...")

for query_lang in LANGUAGES:

    queries = data[query_lang]

    query_embeddings = model.encode(
        [
            "query: " + str(q)
            for q in queries["query"]
        ],
        batch_size=BATCH_SIZE,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    for doc_lang in LANGUAGES:

        print(f"\nEvaluating {query_lang} -> {doc_lang}")

        corpus = prepared[doc_lang]

        for index, query_row in queries.iterrows():

            query_id = str(query_row["query_id"])
            query = str(query_row["query"])

            # Dense scores
            dense_scores = (
                query_embeddings[index]
                @ corpus["embeddings"].T
            )

            # BM25 scores
            sparse_scores = corpus["bm25"].get_scores(
                tokenize(query)
            )

            # Normalize scores per query
            dense_norm = minmax_normalize(dense_scores)
            sparse_norm = minmax_normalize(sparse_scores)

            # Query lexical coverage
            coverage = lexical_coverage(
                query,
                corpus["vocabulary"]
            )

            # Method scores
            method_scores = {
                "dense_only": dense_norm,

                "fixed_hybrid": (
                    (1 - GAMMA_FIXED) * dense_norm
                    + GAMMA_FIXED * sparse_norm
                ),

                "adaptive_hybrid": (
                    (1 - GAMMA_ADAPTIVE * coverage)
                    * dense_norm
                    + GAMMA_ADAPTIVE
                    * coverage
                    * sparse_norm
                )
            }

            for method, scores in method_scores.items():

                ranked_indices = np.argsort(
                    -scores,
                    kind="stable"
                )

                ranked_ids = [
                    corpus["ids"][i]
                    for i in ranked_indices
                ]

                metrics = calculate_metrics(
                    ranked_ids,
                    query_id
                )

                records.append({
                    "query_id": query_id,
                    "query_language": query_lang,
                    "document_language": doc_lang,
                    "retrieval_type": (
                        "same"
                        if query_lang == doc_lang
                        else "cross"
                    ),
                    "method": method,
                    "lexical_coverage": coverage,
                    **metrics
                })


# ==================================================
# SAVE QUERY-LEVEL RESULTS
# ==================================================

results = pd.DataFrame(records)

query_file = os.path.join(
    OUTPUT,
    "statistical_query_level_results.csv"
)

results.to_csv(query_file, index=False)

print("\nQuery-level results saved:", query_file)


# ==================================================
# CLUSTERED PAIRED BOOTSTRAP AND PERMUTATION
# ==================================================

def statistical_test(df, method_a, method_b, metric):

    # Average the nine language-pair results
    # belonging to each shared query ID.
    pivot = df.pivot_table(
        index="query_id",
        columns="method",
        values=metric,
        aggfunc="mean"
    )

    paired = pivot[
        [method_a, method_b]
    ].dropna()

    differences = (
        paired[method_a] - paired[method_b]
    ).to_numpy()

    n = len(differences)

    observed = differences.mean()

    # Cluster bootstrap: query IDs are resampled.
    bootstrap_means = np.empty(
        BOOTSTRAP_ITERATIONS
    )

    for i in range(BOOTSTRAP_ITERATIONS):

        sample = rng.choice(
            differences,
            size=n,
            replace=True
        )

        bootstrap_means[i] = sample.mean()

    ci_low, ci_high = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    # Paired sign-flip permutation test
    extreme = 0
    batch_size = 1000
    completed = 0

    while completed < PERMUTATION_ITERATIONS:

        current_batch = min(
            batch_size,
            PERMUTATION_ITERATIONS - completed
        )

        signs = rng.choice(
            [-1, 1],
            size=(current_batch, n)
        )

        permuted_means = (
            signs * differences
        ).mean(axis=1)

        extreme += np.sum(
            np.abs(permuted_means)
            >= abs(observed)
        )

        completed += current_batch

    p_value = (
        extreme + 1
    ) / (
        PERMUTATION_ITERATIONS + 1
    )

    return {
        "method_A": method_a,
        "method_B": method_b,
        "metric": metric,
        "query_id_clusters": n,
        "mean_difference_A_minus_B": observed,
        "ci_95_lower": ci_low,
        "ci_95_upper": ci_high,
        "permutation_p_value": p_value
    }


# ==================================================
# RUN TESTS
# ==================================================

comparisons = [
    ("adaptive_hybrid", "dense_only"),
    ("fixed_hybrid", "dense_only"),
    ("adaptive_hybrid", "fixed_hybrid")
]

scopes = {
    "overall": results,
    "same_language": results[
        results["retrieval_type"] == "same"
    ],
    "cross_language": results[
        results["retrieval_type"] == "cross"
    ]
}

statistical_results = []

for scope_name, scope_df in scopes.items():

    print("\n" + "=" * 70)
    print("STATISTICAL SCOPE:", scope_name)
    print("=" * 70)

    for method_a, method_b in comparisons:

        for metric in METRICS:

            result = statistical_test(
                scope_df,
                method_a,
                method_b,
                metric
            )

            result["scope"] = scope_name

            statistical_results.append(result)

            print(
                f"\n{method_a} vs {method_b}"
                f" | {metric}"
            )

            print(
                "Mean difference:",
                round(
                    result["mean_difference_A_minus_B"],
                    6
                )
            )

            print(
                "95% CI:",
                round(result["ci_95_lower"], 6),
                "to",
                round(result["ci_95_upper"], 6)
            )

            print(
                "Permutation p-value:",
                round(
                    result["permutation_p_value"],
                    6
                )
            )


# ==================================================
# SAVE STATISTICAL REPORT
# ==================================================

report = pd.DataFrame(statistical_results)

report_file = os.path.join(
    OUTPUT,
    "statistical_significance_report.csv"
)

report.to_csv(report_file, index=False)

print("\n" + "=" * 70)
print("STATISTICAL TESTING COMPLETED")
print("=" * 70)

print("\nSaved files:")
print(query_file)
print(report_file)

print("\nTotal query-level observations:", len(results))
print("Total statistical comparisons:", len(report))
