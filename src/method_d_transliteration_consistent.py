"""Method D rerun with the original-script BM25 comparator aligned to baseline_hybrid.py.

Run from the repository root:
    python src/method_d_transliteration_consistent.py

The ITRANS tokenizer is intentionally retained as in the original Method D implementation.
The original-script tokenizer now uses NFKC + casefold, matching baseline_hybrid.py.
"""
import json
import platform
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import unicodedata

import numpy as np
import pandas as pd
import torch
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer
from indic_transliteration import sanscript

SEED = 42
LANGUAGES = ["hi", "bn", "te"]
SPLITS = ["validation", "test"]
GAMMA_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
TOP_K = 10
BATCH_SIZE = 16
DEVICE = "cpu"
DATA_DIR = Path("data/processed/indicmsmarco_pilot")
OUT_DIR = Path("results/metrics")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_NAME = "intfloat/multilingual-e5-small"

SOURCE_SCRIPTS = {
    "hi": sanscript.DEVANAGARI,
    "bn": sanscript.BENGALI,
    "te": sanscript.TELUGU,
}
np.random.seed(SEED)


def tokenize_original(text):
    """Match the original-script tokenizer used in baseline_hybrid.py."""
    normalized = unicodedata.normalize("NFKC", str(text)).casefold()
    return re.findall(r"\w+", normalized, flags=re.UNICODE)


def tokenize_itrans(text):
    """Preserve Method D's existing lower-case ITRANS tokenization."""
    return re.findall(r"\w+", str(text).lower(), flags=re.UNICODE)


def transliterate_text(text, language):
    try:
        converted = sanscript.transliterate(
            str(text), SOURCE_SCRIPTS[language], sanscript.ITRANS
        )
    except Exception as exc:
        raise RuntimeError(f"Transliteration failed for {language}: {exc}") from exc
    return converted.lower()


def normalize_scores(scores):
    scores = np.asarray(scores, dtype=np.float64)
    low, high = scores.min(), scores.max()
    if high - low < 1e-12:
        return np.zeros_like(scores)
    return (scores - low) / (high - low)


def calculate_metrics(ranking, relevant_index):
    positions = np.where(ranking == relevant_index)[0]
    rank = int(positions[0]) + 1 if len(positions) else None
    return {
        "Recall@1": float(rank is not None and rank <= 1),
        "Recall@5": float(rank is not None and rank <= 5),
        "Recall@10": float(rank is not None and rank <= 10),
        "MRR@10": (1.0 / rank) if rank is not None and rank <= TOP_K else 0.0,
        "nDCG@10": (1.0 / np.log2(rank + 1)) if rank is not None and rank <= TOP_K else 0.0,
    }


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return "not-installed"


print("=" * 72)
print("METHOD D: TOKENIZER-CONSISTENT REPRODUCIBILITY RERUN")
print("=" * 72)

# Load and validate the same 3-language pilot files.
data = {}
reference_ids = None
reference_splits = None
expected_split_counts = {"validation": 150, "test": 150}

for lang in LANGUAGES:
    path = DATA_DIR / f"{lang}.parquet"
    if not path.exists():
        raise FileNotFoundError(path)
    df = pd.read_parquet(path)
    required = {"query_id", "query", "passage", "split", "language"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"{lang}: missing columns {sorted(missing)}")

    df = df.copy()
    df["query_id"] = df["query_id"].astype(str)
    if df["query_id"].duplicated().any():
        raise ValueError(f"{lang}: duplicate query_id values")
    if set(df["language"].astype(str).unique()) != {lang}:
        raise ValueError(f"{lang}: language column does not match filename")

    ids = set(df["query_id"])
    split_map = df.set_index("query_id")["split"].to_dict()
    if reference_ids is None:
        reference_ids = ids
        reference_splits = split_map
    else:
        if ids != reference_ids:
            raise ValueError(f"{lang}: query IDs do not match other languages")
        if split_map != reference_splits:
            raise ValueError(f"{lang}: split assignments do not match other languages")

    counts = df["split"].value_counts().to_dict()
    if counts != {"train": 699, "validation": 150, "test": 150}:
        raise ValueError(f"{lang}: unexpected split counts {counts}")

    data[lang] = {}
    for split in SPLITS:
        part = (
            df[df["split"] == split]
            .copy()
            .sort_values("query_id", kind="stable")
            .reset_index(drop=True)
        )
        if len(part) != expected_split_counts[split]:
            raise ValueError(f"{lang}/{split}: unexpected row count {len(part)}")
        data[lang][split] = part
        print(f"{lang} {split}: {len(part)} records")

# Ensure each partition is disjoint.
train_ids = {qid for qid, split in reference_splits.items() if split == "train"}
val_ids = {qid for qid, split in reference_splits.items() if split == "validation"}
test_ids = {qid for qid, split in reference_splits.items() if split == "test"}
if (train_ids & val_ids) or (train_ids & test_ids) or (val_ids & test_ids):
    raise ValueError("Train/validation/test leakage detected")

print(f"\nAligned IDs: {len(reference_ids)} | validation/test candidate counts: 150 each")
print(f"Loading {MODEL_NAME} explicitly on {DEVICE}...")
model = SentenceTransformer(MODEL_NAME, device=DEVICE)

# Precompute independent representations per split and language.
prepared = {}
for split in SPLITS:
    prepared[split] = {}
    for lang in LANGUAGES:
        print(f"\nPreparing {split}: {lang}")
        df = data[lang][split]
        queries = df["query"].astype(str).tolist()
        passages = df["passage"].astype(str).tolist()

        # Original-script BM25 is now tokenized identically to baseline_hybrid.py.
        original_doc_tokens = [tokenize_original(p) for p in passages]
        original_bm25 = BM25Okapi(original_doc_tokens)

        # Keep the ITRANS conversion and lower-case tokenization unchanged.
        transliterated_queries = [transliterate_text(q, lang) for q in queries]
        transliterated_passages = [transliterate_text(p, lang) for p in passages]
        transliterated_doc_tokens = [tokenize_itrans(p) for p in transliterated_passages]
        transliteration_bm25 = BM25Okapi(transliterated_doc_tokens)

        query_embeddings = model.encode(
            ["query: " + q for q in queries],
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        passage_embeddings = model.encode(
            ["passage: " + p for p in passages],
            batch_size=BATCH_SIZE,
            show_progress_bar=True,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )

        prepared[split][lang] = {
            "df": df,
            "query_embeddings": query_embeddings,
            "passage_embeddings": passage_embeddings,
            "original_bm25": original_bm25,
            "transliteration_bm25": transliteration_bm25,
            "transliterated_queries": transliterated_queries,
        }


def evaluate(split, gamma):
    observations = []
    for query_lang in LANGUAGES:
        qdata = prepared[split][query_lang]
        qdf = qdata["df"]

        for doc_lang in LANGUAGES:
            ddata = prepared[split][doc_lang]
            ddf = ddata["df"]
            doc_ids = ddf["query_id"].astype(str).tolist()
            id_to_position = {qid: i for i, qid in enumerate(doc_ids)}
            dense_matrix = ddata["passage_embeddings"]

            print(f"Evaluating {split}: {query_lang} -> {doc_lang}, gamma={gamma:.1f}")
            for i, row in qdf.iterrows():
                query_id = str(row["query_id"])
                if query_id not in id_to_position:
                    raise ValueError(f"Missing relevant candidate for query_id={query_id}")
                relevant_index = id_to_position[query_id]
                q_embedding = qdata["query_embeddings"][i]

                dense_scores = np.dot(dense_matrix, q_embedding)
                original_sparse = np.asarray(
                    ddata["original_bm25"].get_scores(tokenize_original(row["query"])),
                    dtype=np.float64,
                )
                translit_query = qdata["transliterated_queries"][i]
                transliteration_sparse = np.asarray(
                    ddata["transliteration_bm25"].get_scores(tokenize_itrans(translit_query)),
                    dtype=np.float64,
                )

                dense_norm = normalize_scores(dense_scores)
                original_norm = normalize_scores(original_sparse)
                transliteration_norm = normalize_scores(transliteration_sparse)

                # Same fixed setting selected by the existing baseline validation run.
                fixed_scores = 0.8 * dense_norm + 0.2 * original_norm
                method_d_scores = (1.0 - gamma) * dense_norm + gamma * transliteration_norm

                rankings = {
                    "dense_only": np.argsort(-dense_scores, kind="stable"),
                    "fixed_hybrid": np.argsort(-fixed_scores, kind="stable"),
                    "method_d": np.argsort(-method_d_scores, kind="stable"),
                }
                for method, ranking in rankings.items():
                    observations.append({
                        "split": split,
                        "query_language": query_lang,
                        "document_language": doc_lang,
                        "query_id": query_id,
                        "method": method,
                        "gamma": gamma if method == "method_d" else (0.2 if method == "fixed_hybrid" else 0.0),
                        **calculate_metrics(ranking, relevant_index),
                    })
    return pd.DataFrame(observations)


# Select gamma only on validation data.
print("\n" + "=" * 72)
print("VALIDATION GAMMA SELECTION")
print("=" * 72)
gamma_scores = []
for gamma in GAMMA_GRID:
    validation_results = evaluate("validation", gamma)
    method_d = validation_results[validation_results["method"] == "method_d"]
    gamma_scores.append({
        "gamma": gamma,
        "validation_MRR@10": method_d["MRR@10"].mean(),
    })
    print(f"Gamma={gamma:.1f} | Validation MRR@10={method_d['MRR@10'].mean():.6f}")

gamma_df = pd.DataFrame(gamma_scores)
best_gamma = float(
    gamma_df.sort_values(["validation_MRR@10", "gamma"], ascending=[False, True]).iloc[0]["gamma"]
)
gamma_df.to_csv(OUT_DIR / "method_d_gamma_validation.csv", index=False)
print(f"\nSelected gamma: {best_gamma:.1f}")

# Run the held-out test only after selecting gamma.
print("\n" + "=" * 72)
print("FINAL TEST EVALUATION")
print("=" * 72)
test_results = evaluate("test", best_gamma)
test_results.to_csv(OUT_DIR / "method_d_test_query_level.csv", index=False)

pair_summary = (
    test_results.groupby(["query_language", "document_language", "method"])
    [["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]]
    .mean().reset_index()
)
pair_summary.to_csv(OUT_DIR / "method_d_test_language_pair_summary.csv", index=False)

overall_summary = (
    test_results.groupby("method")
    [["Recall@1", "Recall@5", "Recall@10", "MRR@10", "nDCG@10"]]
    .mean().reset_index()
)
overall_summary.to_csv(OUT_DIR / "method_d_test_overall_summary.csv", index=False)

# Record the execution configuration and input identity for the reproducibility record.
import hashlib
input_hashes = {}
for lang in LANGUAGES:
    file_path = DATA_DIR / f"{lang}.parquet"
    digest = hashlib.sha256(file_path.read_bytes()).hexdigest()
    input_hashes[file_path.name] = digest

environment = {
    "python": platform.python_version(),
    "torch": getattr(torch, "__version__", "unknown"),
    "cuda_available": bool(torch.cuda.is_available()),
    "device_requested": DEVICE,
    "model": MODEL_NAME,
    "batch_size": BATCH_SIZE,
    "seed": SEED,
    "languages": LANGUAGES,
    "split_counts_per_language": {"train": 699, "validation": 150, "test": 150},
    "selected_gamma": best_gamma,
    "package_versions": {
        "sentence-transformers": package_version("sentence-transformers"),
        "transformers": package_version("transformers"),
        "rank-bm25": package_version("rank-bm25"),
        "indic-transliteration": package_version("indic-transliteration"),
        "numpy": package_version("numpy"),
        "pandas": package_version("pandas"),
        "pyarrow": package_version("pyarrow"),
    },
    "input_sha256": input_hashes,
}
(OUT_DIR / "method_d_run_environment.json").write_text(
    json.dumps(environment, ensure_ascii=False, indent=2), encoding="utf-8"
)

print("\nOVERALL TEST RESULTS:")
print(overall_summary.round(6).to_string(index=False))
print("\nSaved:")
for name in [
    "method_d_gamma_validation.csv",
    "method_d_test_query_level.csv",
    "method_d_test_language_pair_summary.csv",
    "method_d_test_overall_summary.csv",
    "method_d_run_environment.json",
]:
    print(OUT_DIR / name)
print("\nMethod D corrected-consistency rerun completed.")
