# Transliteration-Augmented Hybrid Retrieval for Cross-Lingual Information Retrieval in Indian Languages

**Pilot study with Hindi, Bengali, and Telugu**

This repository contains source code, experiment scripts, and selected evaluation outputs for a pilot study of transliteration-augmented hybrid retrieval across Hindi, Bengali, and Telugu.

The study compares BM25, multilingual dense retrieval, fixed hybrid retrieval, adaptive lexical-coverage hybrid retrieval, and Method D, which combines multilingual dense similarity with BM25 scores computed over ITRANS-transliterated text.

This is a retrieval-stage study relevant to RAG. It does **not** evaluate end-to-end answer generation or answer quality.

## Languages and data

| Language | Code | Script |
|---|---|---|
| Hindi | hi | Devanagari |
| Bengali | bn | Bengali |
| Telugu | te | Telugu |

The aligned pilot contains 999 query identifiers, split by query ID into 699 training, 150 validation, and 150 test identifiers. The experiments evaluate nine ordered query-language/document-language pairs. Each test pair uses 150 queries and 150 candidate passages.

The experiment uses the IndicMSMARCO resource associated with IndicRAGSuite. See the AI4Bharat Indic-RAG-Suite dataset at:
https://huggingface.co/datasets/ai4bharat/Indic-Rag-Suite

Follow the dataset's licence and terms of use.

**Raw dataset files are not included in this repository.** Place the three permitted processed files (hi.parquet, bn.parquet, and te.parquet) in data/processed/indicmsmarco_pilot/ locally. The data directory is ignored by Git.

Each query has one identified positive passage. Other candidates are unjudged, not confirmed negatives. Reported nDCG is therefore positive-only and should not be interpreted as a fully judged benchmark metric.

## Retrieval methods

1. **BM25:** lexical retrieval using BM25Okapi.
2. **Dense retrieval:** intfloat/multilingual-e5-small.
3. **Fixed hybrid:** normalized dense and original-script BM25 scores.
4. **Adaptive hybrid:** a query-dependent lexical weight based on lexical coverage.
5. **Method D:** normalized dense retrieval combined with BM25 over ITRANS-transliterated text.

## Repository structure

- src/ — data audits, retrieval baselines, hybrid methods, and statistical analysis.
- results/metrics/ — selected result summaries and diagnostic outputs.
- experiment_environment.txt — environment snapshot.
- requirements.txt — Python dependencies.

### Corrected Method D reproducibility scripts

- src/validate_pilot_inputs.py — validates the three Parquet files, query-ID alignment, selected-positive fields, split counts, and split disjointness.
- src/method_d_transliteration_consistent.py — runs Method D with its original-script BM25 comparator tokenized using Unicode NFKC + casefold, matching src/baseline_hybrid.py. The ITRANS tokenizer is intentionally retained.
- src/analyze_combined_method_d_27.py — adds the nine exploratory Method D versus adaptive-hybrid paired tests to the original 18 Method D comparisons, then applies Holm correction across the combined family of 27.

The historical src/method_d_transliteration.py and src/method_d_significance.py are retained as the original experiment scripts. The corrected rerun is stored under a separate filename to preserve the experiment history.

## Environment for the corrected Method D run

| Component | Version / setting |
|---|---|
| Python | 3.14.6 |
| PyTorch | 2.15.0+cpu |
| CUDA | unavailable |
| Device requested | CPU |
| Sentence Transformers | 6.3.0 |
| Transformers | 5.24.0 |
| rank-bm25 | 0.2.2 |
| indic-transliteration | 2.3.83 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| PyArrow | 26.0.1 |
| Embedding model | intfloat/multilingual-e5-small |
| Batch size | 16 |
| Random seed | 42 |

The run-specific JSON manifest records SHA-256 hashes for the three local Parquet inputs. The exact upstream dataset revision used when those files were first created was not retained.

## Installation

Clone the repository:
git clone https://github.com/Ahmad7264/Multilingual-RAG-Research.git

Change to the repository directory:
cd Multilingual-RAG-Research

Create a virtual environment:
python -m venv .venv

Windows PowerShell activation:
.venv\Scripts\Activate.ps1

Install dependencies:
pip install -r requirements.txt

Check dependency versions against the run manifest before attempting an exact reproduction. The embedding model may be downloaded from Hugging Face on first use.

## Run the corrected Method D experiment

From the repository root, after placing the three local Parquet files in the input directory, run these commands in order:

python src/validate_pilot_inputs.py
python src/method_d_transliteration_consistent.py
python src/method_d_significance.py

The corrected Method D run writes the following files under results/metrics/:

- method_d_gamma_validation.csv
- method_d_test_query_level.csv
- method_d_test_language_pair_summary.csv
- method_d_test_overall_summary.csv
- method_d_run_environment.json
- method_d_significance_report.csv

The selected Method D weight is gamma_D = 0.1, selected on validation MRR@10.

## Exploratory Method D versus adaptive-hybrid analysis

The first Method D significance script evaluates 18 comparisons: Method D versus dense-only and fixed-hybrid retrieval, across three metrics and three scopes.

After adaptive-hybrid query-level results are available, run:

python src/analyze_combined_method_d_27.py --method-d results/metrics/corrected_2026-12-14_method_d_test_query_level.csv --adaptive results/metrics/corrected_2026-12-14_adaptive_comparison_query_level.csv --original-18 results/metrics/corrected_2026-12-14_method_d_significance_18_tests.csv --output results/metrics/recomputed_method_d_27_comparisons.csv

This script adds nine exploratory Method D versus adaptive-hybrid comparisons. It preserves the original 18 test estimates and recalculates Holm-adjusted p-values across all 27 comparisons. The adaptive-hybrid comparisons were added after the initial 18-test analysis and must be described as exploratory.

The reported sensitivity analysis produced four raw p-values below 0.05; none remained significant after Holm correction across the 27-comparison family. This does not establish statistically reliable superiority for Method D.

## Corrected aggregate results

| Method | Recall@10 | MRR@10 | Positive-only nDCG@10 |
|---|---:|---:|---:|
| Dense-only | 0.945185 | 0.835292 | 0.861584 |
| Fixed hybrid | 0.945185 | 0.839271 | 0.864604 |
| Adaptive hybrid | 0.945926 | 0.839230 | 0.864730 |
| Method D | **0.948148** | **0.840270** | **0.866062** |

Method D has the largest aggregate point estimates in this comparison. The observed differences are small and language-pair dependent. No comparison remains statistically significant after the combined Holm correction across 27 tests.

The results/metrics directory may contain historical outputs from earlier experiment versions. Use the corrected run's specifically named outputs and manifest when reproducing the corrected Method D analysis; do not silently mix older and corrected result files.

### Corrected run files archived on 14 December 2026

The following dated files preserve the tokenizer-consistent rerun and the associated exploratory analysis without replacing the earlier result files:

- results/metrics/corrected_2026-12-14_method_d_test_query_level.csv — 4,050 query/method observations.
- results/metrics/corrected_2026-12-14_adaptive_comparison_query_level.csv — 4,050 query/method observations used for the adaptive-hybrid comparison.
- results/metrics/corrected_2026-12-14_method_d_test_language_pair_summary.csv — language-pair summaries.
- results/metrics/corrected_2026-12-14_method_d_test_overall_summary_three_methods.csv — dense-only, fixed-hybrid, and Method D aggregate summary.
- results/metrics/corrected_2026-12-14_overall_summary.csv — four-method aggregate summary including adaptive hybrid.
- results/metrics/corrected_2026-12-14_method_d_gamma_validation.csv — validation gamma grid and MRR@10.
- results/metrics/corrected_2026-12-14_method_d_significance_18_tests.csv — the original 18 Method D paired comparisons.
- results/metrics/corrected_2026-12-14_combined_27_comparisons.csv — combined 18 + 9 exploratory comparison family with Holm adjustment.
- results/metrics/method_d_run_environment.json — CPU/device, package versions, split counts, and input hashes.

The processed Parquet inputs themselves are intentionally not published here. The CSV files contain derived experiment outputs, not the raw source passages.

## Limitations

- The pilot covers three Indian languages and nine ordered language pairs.
- Each pair has 150 test queries and 150 candidate passages.
- One selected positive is identified per query; the remaining candidates are unjudged.
- Four cross-language directions in the original-script BM25 diagnostic have all-zero scores for every query; other cross-language directions also have a very high frequency of all-zero scores. Tie-break rankings are not lexical evidence.
- The exact upstream dataset revision was not retained.
- The study does not evaluate answer generation or end-to-end RAG quality.

## Author

**Md Dilshad**  
Department of Computer Science and Engineering  
KL University, Andhra Pradesh, India

## Citation

Please cite the associated manuscript after its publication details become available:

Md Dilshad, *Transliteration-Augmented Hybrid Retrieval for Cross-Lingual Information Retrieval in Indian Languages: A Pilot Study with Hindi, Bengali, and Telugu*, manuscript in preparation.

## License

This repository is distributed under the MIT License. See the LICENSE file.
