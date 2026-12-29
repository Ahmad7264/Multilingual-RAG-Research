# Transliteration-Augmented Hybrid Retrieval for Cross-Lingual Information Retrieval in Indian Languages

**Pilot study with Hindi, Bengali, and Telugu**

[![Latest release](https://img.shields.io/github/v/release/Ahmad7264/Multilingual-RAG-Research?label=GitHub%20release)](https://github.com/Ahmad7264/Multilingual-RAG-Research/releases/tag/v1.0.2)
[![Zenodo DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25755630.svg)](https://doi.org/10.5281/zenodo.25755630)

This repository contains source code, experiment scripts, and selected evaluation outputs for a pilot study of transliteration-augmented hybrid retrieval across Hindi, Bengali, and Telugu.

The study compares five retrieval configurations: BM25, multilingual dense retrieval, fixed hybrid retrieval, adaptive lexical-coverage hybrid retrieval, and Method D, which combines multilingual dense similarity with BM25 scores computed over ITRANS-transliterated text.

**Scope:** This is a retrieval-stage study relevant to retrieval-augmented generation (RAG). It does **not** evaluate end-to-end answer generation or answer quality.

## Experimental overview

The workflow below summarizes the dataset partition, validation protocol, retrieval configurations, ranking metrics, and paired statistical analysis.

![Experimental workflow for the Hindi, Bengali, and Telugu retrieval pilot](images/figure1_experimental_workflow.svg)

## Main results

### Aggregate test performance

The corrected 14 December 2026 results are shown below. Method D has the largest aggregate point estimates among the four dense/hybrid configurations, but the observed gains are small and **none of the 27 paired comparisons remains statistically significant after Holm correction**.

| Method | Recall@10 | MRR@10 | Positive-only nDCG@10 |
|---|---:|---:|---:|
| Dense-only | 0.945185 | 0.835292 | 0.861584 |
| Fixed hybrid | 0.945185 | 0.839271 | 0.864604 |
| Adaptive hybrid | 0.945926 | 0.839230 | 0.864730 |
| **Method D** | **0.948148** | **0.840270** | **0.866062** |

![Aggregate comparison of Recall@10, MRR@10, and positive-only nDCG@10](images/figure2_aggregate_performance.svg)

[Open the vector SVG](images/figure2_aggregate_performance.svg)

*The vertical axis in Figure 2 is truncated to 0.80–0.975 to make the small score differences visible.*

### Language-pair differences

Figure 3 shows Method D minus dense-only differences for MRR@10 and positive-only nDCG@10 across the nine ordered query-language/document-language pairs. Positive values favour Method D; negative values favour dense-only retrieval. These are descriptive point-estimate differences, not significance tests for individual language pairs.

![Heatmaps of Method D minus dense-only MRR and positive-only nDCG by language pair](images/figure3_language_pair_differences.svg)

[Open the vector SVG](images/figure3_language_pair_differences.svg)

Language codes: `hi` = Hindi, `bn` = Bengali, and `te` = Telugu. Rows represent query language and columns represent document language.

## Languages and data

| Language | Code | Script |
|---|---|---|
| Hindi | `hi` | Devanagari |
| Bengali | `bn` | Bengali |
| Telugu | `te` | Telugu |

The aligned pilot contains 999 query identifiers, partitioned by query ID into 699 training, 150 validation, and 150 test identifiers. The three language files have aligned identifiers and split assignments. The experiments evaluate nine ordered query-language/document-language pairs. Each test pair uses 150 queries and 150 candidate passages.

The experiment uses the IndicMSMARCO resource associated with IndicRAGSuite. See the [AI4Bharat Indic-RAG-Suite dataset](https://huggingface.co/datasets/ai4bharat/Indic-Rag-Suite) and follow the dataset provider's licence and terms of use.

**Raw Parquet dataset files are not included in this repository or the Zenodo archive.** For a local reproduction, place the permitted processed files (`hi.parquet`, `bn.parquet`, and `te.parquet`) in `data/processed/indicmsmarco_pilot/`. This data directory is ignored by Git.

Each query has one identified positive passage. The remaining candidates are unjudged, not confirmed negatives. Accordingly, reported nDCG is **positive-only nDCG** and should not be interpreted as a fully judged benchmark metric.

## Retrieval methods

1. **BM25:** lexical retrieval using `BM25Okapi` on original-script text.
2. **Dense retrieval:** frozen `intfloat/multilingual-e5-small` embeddings.
3. **Fixed hybrid:** normalized dense and original-script BM25 scores with a fixed fusion weight.
4. **Adaptive hybrid:** a query-dependent lexical weight based on lexical coverage in the target document collection.
5. **Method D:** normalized dense retrieval combined with BM25 over ITRANS-transliterated query and document text.

The corrected rerun makes the original-script BM25 comparator consistent with the baseline tokenizer (Unicode NFKC normalization, `casefold()`, and Unicode-aware tokenization). The ITRANS tokenization path is retained as implemented for Method D.

## Corrected release and reproducibility status

The corrected tokenizer-consistent rerun, query-level evaluation outputs, updated aggregate summary, and corrected Figure 2 are included in the **[v1.0.2 GitHub release](https://github.com/Ahmad7264/Multilingual-RAG-Research/releases/tag/v1.0.2)** and archived on Zenodo:

- **Version:** `v1.0.2`
- **Zenodo version DOI:** [10.5281/zenodo.25755630](https://doi.org/10.5281/zenodo.25755630)
- **GitHub release:** [v1.0.2 – Corrected Results and Reproducibility Update](https://github.com/Ahmad7264/Multilingual-RAG-Research/releases/tag/v1.0.2)

### Corrected Method D environment

| Component | Version / setting |
|---|---|
| Operating system | Windows 11 Home Single Language |
| Python | 3.14.6 |
| PyTorch | 2.15.0+cpu |
| CUDA | Unavailable; CPU explicitly requested |
| Sentence Transformers | 6.3.0 |
| Transformers | 5.24.0 |
| `rank-bm25` | 0.2.2 |
| `indic-transliteration` | 2.3.83 |
| NumPy | 2.5.5 |
| pandas | 3.1.1 |
| PyArrow | 26.0.1 |
| Embedding model | `intfloat/multilingual-e5-small` |
| Batch size | 16 |
| Random seed | 42 |

The corrected run selected the following fusion weights on validation MRR@10: fixed hybrid `γ = 0.2`, adaptive hybrid `γ = 0.2`, and Method D `γ_D = 0.1`. The run-specific JSON manifest records SHA-256 hashes for the three local Parquet inputs. The exact upstream dataset revision used when those files were first created was not retained.

## Repository structure

- `src/` — data audits, retrieval baselines, hybrid methods, and statistical analysis.
- `results/metrics/` — selected aggregate, language-pair, query-level, validation, and statistical outputs.
- `images/` — original vector figures used in this README.
- `experiment_environment.txt` — sanitized software and execution environment summary.
- `results/metrics/historical/` — superseded, undated outputs retained for research history; do not use them as the canonical results for the current manuscript.
- `requirements.txt` — Python dependencies.

## Installation

Clone the repository and enter its directory:

```bash
git clone https://github.com/Ahmad7264/Multilingual-RAG-Research.git
cd Multilingual-RAG-Research
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Check installed package versions against the run manifest before attempting an exact reproduction. The embedding model may be downloaded from Hugging Face on first use. The source Parquet files must be obtained separately under the dataset provider's access and licence conditions.

## Reproducing the corrected Method D run

From the repository root, after placing the three local Parquet files in `data/processed/indicmsmarco_pilot/`, run:

```bash
python src/validate_pilot_inputs.py
python src/method_d_transliteration_consistent.py
python src/method_d_significance.py
```

The validation script checks the three Parquet inputs, query-ID alignment, selected-positive fields, split counts, and split disjointness. The corrected Method D script runs the transliteration-augmented retrieval and records its environment and input hashes. The significance script produces the original 18 comparisons of Method D against dense-only and fixed-hybrid retrieval.

The selected Method D weight is `γ_D = 0.1`, chosen on validation MRR@10. The run-specific outputs are written under `results/metrics/`; filenames from earlier runs may also be present, so use the dated corrected files listed below when referring to the 14 December 2026 results.

## Combined statistical analysis: 27 comparisons

The initial analysis contained 18 comparisons: Method D versus dense-only and fixed-hybrid retrieval, across three metrics (`Recall@10`, `MRR@10`, and `nDCG@10`) and three scopes (overall, same-language, and cross-language).

Nine additional Method D versus adaptive-hybrid comparisons were added as exploratory analyses after the initial 18-test analysis. To reproduce the combined family and Holm adjustment, run:

```bash
python src/analyze_combined_method_d_27.py \
  --method-d results/metrics/corrected_2026-12-14_method_d_test_query_level.csv \
  --adaptive results/metrics/corrected_2026-12-14_adaptive_comparison_query_level.csv \
  --original-18 results/metrics/corrected_2026-12-14_method_d_significance_18_tests.csv \
  --output results/metrics/recomputed_method_d_27_comparisons.csv
```

The combined family contains 27 comparisons (18 originally specified + 9 exploratory additions). Four raw permutation p-values were below 0.05, but **no comparison remained significant after Holm correction**. This does not establish statistically reliable superiority for Method D. The adaptive-hybrid contrasts must continue to be identified as exploratory.

## Corrected result files archived on 14 December 2026

The following dated files preserve the tokenizer-consistent rerun and associated analyses:

- `results/metrics/corrected_2026-12-14_method_d_test_query_level.csv` — 4,050 test observations across the three methods in the Method D run.
- `results/metrics/corrected_2026-12-14_adaptive_comparison_query_level.csv` — 4,050 matched test observations used for the adaptive-hybrid comparison.
- `results/metrics/corrected_2026-12-14_method_d_test_language_pair_summary.csv` — language-pair summaries.
- `results/metrics/corrected_2026-12-14_method_d_test_overall_summary_three_methods.csv` — dense-only, fixed-hybrid, and Method D aggregate summary.
- `results/metrics/corrected_2026-12-14_overall_summary.csv` — four-method aggregate summary including adaptive hybrid.
- `results/metrics/corrected_2026-12-14_method_d_gamma_validation.csv` — validation gamma grid and MRR@10.
- `results/metrics/corrected_2026-12-14_method_d_significance_18_tests.csv` — original 18 paired comparisons.
- `results/metrics/corrected_2026-12-14_combined_27_comparisons.csv` — combined 18 + 9 exploratory comparisons with Holm adjustment.
- `results/metrics/method_d_run_environment.json` — CPU/device settings, package versions, split counts, and input hashes.

Superseded, undated outputs are retained under `results/metrics/historical/` for provenance only. Use the corrected, dated outputs and the run manifest when reproducing or citing the current Method D analysis; do not mix historical files with the corrected results.

## Interpretation and limitations

- The pilot covers three Indian languages and nine ordered language pairs, with 150 test query identifiers per pair.
- Only one selected positive is identified for each query; other candidates are unjudged.
- The reported nDCG is positive-only nDCG, not a fully judged benchmark measure.
- In four cross-language directions, all original-script BM25 scores were zero for every query. Two further cross-language directions had 149 of 150 all-zero queries. Tie-break rankings in these cases are not lexical evidence.
- The observed aggregate gains for Method D are small and language-pair dependent; no comparison is significant after the combined Holm correction.
- The exact upstream dataset revision was not retained, although SHA-256 hashes of the processed input files are recorded in the run manifest.
- The study evaluates retrieval only; it does not evaluate answer generation or end-to-end RAG quality.

## Citation

**Software release (Zenodo):**

Md Dilshad. (2026). *Multilingual-RAG-Research: Corrected Results and Reproducibility Update* (Version v1.0.2) [Computer software]. Zenodo. [https://doi.org/10.5281/zenodo.25755630](https://doi.org/10.5281/zenodo.25755630)

The associated research manuscript is currently in preparation. Once publication details are available, this section will be updated with the paper citation.

## Author

**Md Dilshad**  
Department of Computer Science and Engineering  
KL University, Andhra Pradesh, India

## License

This repository is distributed under the MIT License. See [LICENSE](LICENSE).
