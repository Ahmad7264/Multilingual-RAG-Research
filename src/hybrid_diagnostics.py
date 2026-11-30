
import re
import numpy as np
import pandas as pd

from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

# ---------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------

ROOT = Path(".")
DATA_DIR = ROOT / "data" / "processed" / "indicmsmarco_pilot"
OUTPUT_DIR = ROOT / "results" / "metrics"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

LANGUAGES = ["hi", "bn", "te"]
GAMMA = 0.2
TOP_K = 10
MODEL_NAME = "intfloat/multilingual-e5-small"

RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# ---------------------------------------------------------
# TEXT PROCESSING
# ---------------------------------------------------------

def tokenize(text):
    text = str(text).lower()
    return re.findall(r"\w+", text, flags=re.UNICODE)


def minmax_normalize(scores):
    scores = np.asarray(scores, dtype=np.float64)

    minimum = scores.min()
    maximum = scores.max()

    if maximum - minimum < 1e-12:
        return np.zeros_like(scores)

    return (scores - minimum) / (maximum - minimum)


def lexical_coverage(query, corpus_vocabulary):
    tokens = tokenize(query)

    if not tokens:
        return 0.0

    matched = sum(1 for token in tokens if token in corpus_vocabulary)

    return matched / len(tokens)


def ranking_indices(scores):
    # Stable sorting makes ties deterministic.
    return np.argsort(-scores, kind="mergesort")


# ---------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------

print("=" * 70)
print("HYBRID RETRIEVAL DIAGNOSTICS")
print("=" * 70)

data = {}

for lang in LANGUAGES:
    file_path = DATA_DIR / f"{lang}.parquet"

    if not file_path.exists():
        raise FileNotFoundError(f"Dataset not found: {file_path}")

    df = pd.read_parquet(file_path)

    required = {"query_id", "query", "passage", "split"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"{lang}.parquet is missing columns: {missing}"
        )

    test_df = df[df["split"] == "test"].copy()
    test_df = test_df.reset_index(drop=True)

    if len(test_df) == 0:
        raise ValueError(f"No test records found for {lang}")

    data[lang] = test_df

    print(f"{lang}: {len(test_df)} test records loaded")


# ---------------------------------------------------------
# LOAD MULTILINGUAL E5
# ---------------------------------------------------------

print("\nLoading multilingual E5 model...")

model = SentenceTransformer(MODEL_NAME)


# ---------------------------------------------------------
# PREPARE DOCUMENT CORPORA
# ---------------------------------------------------------

corpora = {}

for lang in LANGUAGES:
    print(f"\nPreparing document corpus: {lang}")

    df = data[lang]

    passages = df["passage"].fillna("").astype(str).tolist()
    tokenized_passages = [tokenize(p) for p in passages]

    vocabulary = set()

    for tokens in tokenized_passages:
        vocabulary.update(tokens)

    bm25 = BM25Okapi(tokenized_passages)

    passage_embeddings = model.encode(
        ["passage: " + p for p in passages],
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    corpora[lang] = {
        "df": df,
        "passages": passages,
        "tokens": tokenized_passages,
        "vocabulary": vocabulary,
        "bm25": bm25,
        "embeddings": passage_embeddings
    }

    print(f"Documents: {len(passages)}")
    print(f"Vocabulary size: {len(vocabulary)}")


# ---------------------------------------------------------
# PREPARE QUERY EMBEDDINGS
# ---------------------------------------------------------

query_embeddings = {}

for lang in LANGUAGES:
    print(f"\nEncoding queries: {lang}")

    queries = data[lang]["query"].fillna("").astype(str).tolist()

    embeddings = model.encode(
        ["query: " + q for q in queries],
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    query_embeddings[lang] = embeddings


# ---------------------------------------------------------
# RUN DIAGNOSTICS
# ---------------------------------------------------------

query_results = []

for query_lang in LANGUAGES:

    query_df = data[query_lang]

    for document_lang in LANGUAGES:

        print(f"\nAnalyzing {query_lang} -> {document_lang}")

        corpus = corpora[document_lang]

        doc_df = corpus["df"]
        bm25 = corpus["bm25"]
        doc_embeddings = corpus["embeddings"]
        vocabulary = corpus["vocabulary"]

        if not query_df["query_id"].reset_index(drop=True).equals(
            doc_df["query_id"].reset_index(drop=True)
        ):
            raise ValueError(
                f"Query ID order mismatch: {query_lang} -> {document_lang}"
            )

        for i, row in query_df.iterrows():

            query_id = row["query_id"]
            query_text = str(row["query"])

            # Dense retrieval scores
            q_embedding = query_embeddings[query_lang][i]

            dense_scores = np.dot(
                doc_embeddings,
                q_embedding
            )

            # BM25 sparse retrieval scores
            query_tokens = tokenize(query_text)
            sparse_scores = np.asarray(
                bm25.get_scores(query_tokens),
                dtype=np.float64
            )

            # Normalize both score distributions
            dense_norm = minmax_normalize(dense_scores)
            sparse_norm = minmax_normalize(sparse_scores)

            # Adaptive lexical weight
            coverage = lexical_coverage(
                query_text,
                vocabulary
            )

            adaptive_beta = GAMMA * coverage

            # Hybrid scoring
            fixed_scores = (
                (1 - GAMMA) * dense_norm
                + GAMMA * sparse_norm
            )

            adaptive_scores = (
                (1 - adaptive_beta) * dense_norm
                + adaptive_beta * sparse_norm
            )

            # Rankings
            dense_rank = ranking_indices(dense_scores)
            fixed_rank = ranking_indices(fixed_scores)
            adaptive_rank = ranking_indices(adaptive_scores)

            dense_top10 = set(dense_rank[:TOP_K])
            fixed_top10 = set(fixed_rank[:TOP_K])
            adaptive_top10 = set(adaptive_rank[:TOP_K])

            # BM25 diagnostics
            nonzero_count = int(
                np.sum(sparse_scores > 1e-12)
            )

            sparse_max = float(sparse_scores.max())
            sparse_mean = float(sparse_scores.mean())

            # Ranking changes
            fixed_overlap = len(
                dense_top10.intersection(fixed_top10)
            ) / TOP_K

            adaptive_overlap = len(
                dense_top10.intersection(adaptive_top10)
            ) / TOP_K

            fixed_top1_changed = int(
                dense_rank[0] != fixed_rank[0]
            )

            adaptive_top1_changed = int(
                dense_rank[0] != adaptive_rank[0]
            )

            query_results.append({
                "query_language": query_lang,
                "document_language": document_lang,
                "query_id": query_id,

                "query_token_count": len(query_tokens),
                "lexical_coverage": coverage,
                "adaptive_beta": adaptive_beta,

                "bm25_nonzero_documents": nonzero_count,
                "bm25_nonzero_fraction": (
                    nonzero_count / len(sparse_scores)
                ),
                "bm25_max_score": sparse_max,
                "bm25_mean_score": sparse_mean,

                "dense_sparse_top10_overlap": fixed_overlap,
                "adaptive_dense_top10_overlap": adaptive_overlap,

                "fixed_top1_changed": fixed_top1_changed,
                "adaptive_top1_changed": adaptive_top1_changed,

                "fixed_top10_changed": int(
                    fixed_overlap < 1.0
                ),
                "adaptive_top10_changed": int(
                    adaptive_overlap < 1.0
                )
            })


# ---------------------------------------------------------
# SAVE QUERY-LEVEL RESULTS
# ---------------------------------------------------------

query_results_df = pd.DataFrame(query_results)

query_output = (
    OUTPUT_DIR / "hybrid_diagnostics_query_level.csv"
)

query_results_df.to_csv(query_output, index=False)


# ---------------------------------------------------------
# AGGREGATE LANGUAGE-PAIR RESULTS
# ---------------------------------------------------------

summary = (
    query_results_df
    .groupby(["query_language", "document_language"])
    .agg(
        query_count=("query_id", "count"),

        avg_lexical_coverage=("lexical_coverage", "mean"),
        avg_adaptive_beta=("adaptive_beta", "mean"),

        avg_bm25_nonzero_docs=(
            "bm25_nonzero_documents", "mean"
        ),

        avg_bm25_nonzero_fraction=(
            "bm25_nonzero_fraction", "mean"
        ),

        zero_bm25_queries=(
            "bm25_nonzero_documents",
            lambda x: int((x == 0).sum())
        ),

        avg_bm25_max_score=("bm25_max_score", "mean"),

        avg_fixed_top10_overlap=(
            "dense_sparse_top10_overlap", "mean"
        ),

        avg_adaptive_top10_overlap=(
            "adaptive_dense_top10_overlap", "mean"
        ),

        fixed_top1_change_rate=(
            "fixed_top1_changed", "mean"
        ),

        adaptive_top1_change_rate=(
            "adaptive_top1_changed", "mean"
        ),

        fixed_top10_change_rate=(
            "fixed_top10_changed", "mean"
        ),

        adaptive_top10_change_rate=(
            "adaptive_top10_changed", "mean"
        )
    )
    .reset_index()
)

summary_output = (
    OUTPUT_DIR / "hybrid_diagnostics_language_pair_summary.csv"
)

summary.to_csv(summary_output, index=False)


# ---------------------------------------------------------
# PRINT RESULTS
# ---------------------------------------------------------

print("\n" + "=" * 70)
print("LANGUAGE-PAIR DIAGNOSTIC SUMMARY")
print("=" * 70)

display_columns = [
    "query_language",
    "document_language",
    "avg_lexical_coverage",
    "avg_adaptive_beta",
    "avg_bm25_nonzero_fraction",
    "zero_bm25_queries",
    "fixed_top1_change_rate",
    "adaptive_top1_change_rate"
]

print(
    summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("SAME-LANGUAGE vs CROSS-LANGUAGE SUMMARY")
print("=" * 70)

query_results_df["pair_type"] = np.where(
    query_results_df["query_language"]
    == query_results_df["document_language"],
    "same_language",
    "cross_language"
)

scope_summary = (
    query_results_df
    .groupby("pair_type")
    .agg(
        queries=("query_id", "count"),
        avg_lexical_coverage=("lexical_coverage", "mean"),
        avg_adaptive_beta=("adaptive_beta", "mean"),
        avg_bm25_nonzero_fraction=(
            "bm25_nonzero_fraction", "mean"
        ),
        avg_fixed_top1_change=(
            "fixed_top1_changed", "mean"
        ),
        avg_adaptive_top1_change=(
            "adaptive_top1_changed", "mean"
        )
    )
    .reset_index()
)

print(scope_summary.round(4).to_string(index=False))

print("\nSaved files:")
print(query_output)
print(summary_output)

print("\n" + "=" * 70)
print("HYBRID DIAGNOSTICS COMPLETED")
print("=" * 70)
