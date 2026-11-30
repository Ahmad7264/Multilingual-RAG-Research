
import re
import numpy as np
import pandas as pd

from pathlib import Path
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from indic_transliteration import sanscript

# =========================================================
# METHOD D: TRANSLITERATION-AUGMENTED HYBRID RETRIEVAL
# =========================================================

SEED = 42
LANGUAGES = ["hi", "bn", "te"]
GAMMA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TOP_K = 10

DATA_DIR = Path("data/processed/indicmsmarco_pilot")
OUT_DIR = Path("results/metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "intfloat/multilingual-e5-small"

SOURCE_SCRIPTS = {
    "hi": sanscript.DEVANAGARI,
    "bn": sanscript.BENGALI,
    "te": sanscript.TELUGU
}

np.random.seed(SEED)


# =========================================================
# TEXT UTILITIES
# =========================================================

def tokenize(text):
    return re.findall(
        r"\w+",
        str(text).lower(),
        flags=re.UNICODE
    )


def transliterate_text(text, language):
    text = str(text)

    try:
        converted = sanscript.transliterate(
            text,
            SOURCE_SCRIPTS[language],
            sanscript.ITRANS
        )
    except Exception as exc:
        raise RuntimeError(
            f"Transliteration failed for language {language}: {exc}"
        )

    return converted.lower()


def normalize_scores(scores):
    scores = np.asarray(scores, dtype=np.float64)

    low = scores.min()
    high = scores.max()

    if high - low < 1e-12:
        return np.zeros_like(scores)

    return (scores - low) / (high - low)


# =========================================================
# METRICS
# =========================================================

def calculate_metrics(ranking, relevant_index):
    rank_positions = np.where(ranking == relevant_index)[0]

    if len(rank_positions) == 0:
        reciprocal_rank = 0.0
        relevant_rank = None
    else:
        relevant_rank = int(rank_positions[0]) + 1
        reciprocal_rank = 1.0 / relevant_rank

    return {
        "Recall@1": float(relevant_rank is not None and relevant_rank <= 1),
        "Recall@5": float(relevant_rank is not None and relevant_rank <= 5),
        "Recall@10": float(relevant_rank is not None and relevant_rank <= 10),
        "MRR@10": reciprocal_rank if relevant_rank is not None and relevant_rank <= 10 else 0.0,
        "nDCG@10": (
            1.0 / np.log2(relevant_rank + 1)
            if relevant_rank is not None and relevant_rank <= 10
            else 0.0
        )
    }


# =========================================================
# LOAD DATA
# =========================================================

print("=" * 70)
print("METHOD D: TRANSLITERATION-AUGMENTED HYBRID")
print("=" * 70)

data = {}

for lang in LANGUAGES:
    path = DATA_DIR / f"{lang}.parquet"

    if not path.exists():
        raise FileNotFoundError(path)

    df = pd.read_parquet(path)

    required = {"query_id", "query", "passage", "split"}
    missing = required - set(df.columns)

    if missing:
        raise ValueError(f"{lang}: missing columns {missing}")

    data[lang] = {}

    for split in ["validation", "test"]:
        part = (
            df[df["split"] == split]
            .copy()
            .reset_index(drop=True)
        )

        if part.empty:
            raise ValueError(f"{lang}: empty {split} split")

        data[lang][split] = part

        print(f"{lang} {split}: {len(part)} records")


# =========================================================
# LOAD MODEL
# =========================================================

print("\nLoading multilingual E5...")
model = SentenceTransformer(MODEL_NAME)


# =========================================================
# PRECOMPUTE QUERY AND DOCUMENT REPRESENTATIONS
# =========================================================

prepared = {}

for split in ["validation", "test"]:
    prepared[split] = {}

    for lang in LANGUAGES:
        print(f"\nPreparing {split}: {lang}")

        df = data[lang][split]

        queries = df["query"].fillna("").astype(str).tolist()
        passages = df["passage"].fillna("").astype(str).tolist()

        # Original text BM25
        original_doc_tokens = [
            tokenize(p) for p in passages
        ]

        original_bm25 = BM25Okapi(original_doc_tokens)

        # Common ITRANS representation
        transliterated_queries = [
            transliterate_text(q, lang) for q in queries
        ]

        transliterated_passages = [
            transliterate_text(p, lang) for p in passages
        ]

        transliterated_doc_tokens = [
            tokenize(p) for p in transliterated_passages
        ]

        transliteration_bm25 = BM25Okapi(
            transliterated_doc_tokens
        )

        # Dense embeddings with correct E5 prefixes
        query_embeddings = model.encode(
            ["query: " + q for q in queries],
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        passage_embeddings = model.encode(
            ["passage: " + p for p in passages],
            batch_size=32,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True
        )

        prepared[split][lang] = {
            "df": df,
            "query_embeddings": query_embeddings,
            "passage_embeddings": passage_embeddings,
            "original_bm25": original_bm25,
            "transliteration_bm25": transliteration_bm25,
            "transliterated_queries": transliterated_queries
        }


# =========================================================
# EVALUATION FUNCTION
# =========================================================

def evaluate(split, gamma):
    observations = []

    for query_lang in LANGUAGES:
        qdata = prepared[split][query_lang]
        qdf = qdata["df"]

        for doc_lang in LANGUAGES:
            ddata = prepared[split][doc_lang]
            ddf = ddata["df"]

            print(
                f"Evaluating {split}: "
                f"{query_lang} -> {doc_lang}, gamma={gamma}"
            )

            # Map document IDs to their candidate positions
            doc_ids = ddf["query_id"].tolist()
            id_to_position = {
                query_id: position
                for position, query_id in enumerate(doc_ids)
            }

            dense_matrix = ddata["passage_embeddings"]

            for i, row in qdf.iterrows():
                query_id = row["query_id"]

                if query_id not in id_to_position:
                    raise ValueError(
                        f"Missing relevant document for {query_id}"
                    )

                relevant_index = id_to_position[query_id]

                q_embedding = qdata["query_embeddings"][i]

                dense_scores = np.dot(
                    dense_matrix,
                    q_embedding
                )

                query_tokens = tokenize(row["query"])

                original_sparse = np.asarray(
                    ddata["original_bm25"].get_scores(query_tokens),
                    dtype=np.float64
                )

                transliterated_query = (
                    qdata["transliterated_queries"][i]
                )

                transliteration_sparse = np.asarray(
                    ddata["transliteration_bm25"].get_scores(
                        tokenize(transliterated_query)
                    ),
                    dtype=np.float64
                )

                dense_norm = normalize_scores(dense_scores)
                original_norm = normalize_scores(original_sparse)
                transliteration_norm = normalize_scores(
                    transliteration_sparse
                )

                # Existing fixed hybrid baseline
                fixed_scores = (
                    0.8 * dense_norm
                    + 0.2 * original_norm
                )

                # Method D: dense + transliteration BM25
                method_d_scores = (
                    (1.0 - gamma) * dense_norm
                    + gamma * transliteration_norm
                )

                rankings = {
    "dense_only": np.argsort(-dense_scores, kind="stable"),
    "fixed_hybrid": np.argsort(-fixed_scores, kind="stable"),
    "method_d": np.argsort(-method_d_scores, kind="stable")
}

                for method, ranking in rankings.items():
                    metrics = calculate_metrics(
                        ranking,
                        relevant_index
                    )

                    observations.append({
                        "split": split,
                        "query_language": query_lang,
                        "document_language": doc_lang,
                        "query_id": query_id,
                        "method": method,
                        "gamma": gamma if method == "method_d" else (
                            0.2 if method == "fixed_hybrid" else 0.0
                        ),
                        **metrics
                    })

    return pd.DataFrame(observations)


# =========================================================
# VALIDATION: SELECT GAMMA
# =========================================================

print("\n" + "=" * 70)
print("VALIDATION GAMMA SELECTION")
print("=" * 70)

validation_runs = []
gamma_scores = []

for gamma in GAMMA_GRID:
    result = evaluate("validation", gamma)

    method_d = result[result["method"] == "method_d"]

    mean_mrr = method_d["MRR@10"].mean()

    gamma_scores.append({
        "gamma": gamma,
        "validation_MRR@10": mean_mrr
    })

    validation_runs.append(result)

    print(f"Gamma={gamma:.1f} | Validation MRR@10={mean_mrr:.6f}")

gamma_df = pd.DataFrame(gamma_scores)

best_gamma = float(
    gamma_df.sort_values(
        ["validation_MRR@10", "gamma"],
        ascending=[False, True]
    ).iloc[0]["gamma"]
)

gamma_df.to_csv(
    OUT_DIR / "method_d_gamma_validation.csv",
    index=False
)

print(f"\nSelected gamma: {best_gamma}")


# =========================================================
# FINAL TEST EVALUATION
# =========================================================

print("\n" + "=" * 70)
print("FINAL TEST EVALUATION")
print("=" * 70)

test_results = evaluate("test", best_gamma)

test_results.to_csv(
    OUT_DIR / "method_d_test_query_level.csv",
    index=False
)

# Language-pair summary
pair_summary = (
    test_results
    .groupby([
        "query_language",
        "document_language",
        "method"
    ])
    [["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]]
    .mean()
    .reset_index()
)

pair_summary.to_csv(
    OUT_DIR / "method_d_test_language_pair_summary.csv",
    index=False
)

# Overall summary
overall_summary = (
    test_results
    .groupby("method")
    [["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]]
    .mean()
    .reset_index()
)

overall_summary.to_csv(
    OUT_DIR / "method_d_test_overall_summary.csv",
    index=False
)

print("\nSELECTED GAMMA:")
print(best_gamma)

print("\nOVERALL TEST RESULTS:")
print(overall_summary.round(4).to_string(index=False))

print("\nLANGUAGE-PAIR TEST RESULTS:")
print(pair_summary.round(4).to_string(index=False))

print("\nSaved files:")
print(OUT_DIR / "method_d_gamma_validation.csv")
print(OUT_DIR / "method_d_test_query_level.csv")
print(OUT_DIR / "method_d_test_language_pair_summary.csv")
print(OUT_DIR / "method_d_test_overall_summary.csv")

print("\n" + "=" * 70)
print("METHOD D EXPERIMENT COMPLETED")
print("=" * 70)
