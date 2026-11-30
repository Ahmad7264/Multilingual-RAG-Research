\# Transliteration-Augmented Hybrid Retrieval for Cross-Lingual Information Retrieval in Indian Languages



\*\*A Pilot Study with Hindi, Bengali, and Telugu\*\*



\[!\[Repository](https://img.shields.io/badge/GitHub-Research%20Code-black?logo=github)](https://github.com/Ahmad7264/Multilingual-RAG-Research)

\[!\[Language](https://img.shields.io/badge/Language-Python-blue)]()

\[!\[Status](https://img.shields.io/badge/Status-Research%20Project-orange)]()



\## Overview



This repository contains the source code, experimental implementations, and evaluation results for a research study on cross-lingual information retrieval in Indian languages.



The study investigates whether transliteration can provide an additional lexical retrieval signal when combined with multilingual dense retrieval. The experiments focus on Hindi, Bengali, and Telugu and compare lexical, dense, and hybrid retrieval configurations.



The primary objective is to examine the contribution of transliteration-based lexical matching in cross-lingual retrieval settings.



\*\*Note:\*\* This work evaluates the retrieval component relevant to Retrieval-Augmented Generation (RAG). It does not include end-to-end language-model generation or answer-quality evaluation.



\## Research Objectives



\- Evaluate lexical retrieval across same-language and cross-language settings.

\- Establish a multilingual dense retrieval baseline.

\- Compare fixed and adaptive hybrid retrieval strategies.

\- Investigate transliteration-augmented lexical retrieval.

\- Examine retrieval effectiveness using standard ranking metrics.

\- Assess observed differences through paired statistical testing.



\## Languages



The pilot experiments cover three Indian languages:



| Language | Code | Script |

|---|---|---|

| Hindi | hi | Devanagari |

| Bengali | bn | Bengali |

| Telugu | te | Telugu |



\## Retrieval Methods



The study implements five retrieval configurations:



1\. \*\*BM25:\*\* Lexical retrieval using BM25Okapi.

2\. \*\*Dense Retrieval:\*\* Multilingual embeddings using `intfloat/multilingual-e5-small`.

3\. \*\*Fixed Hybrid Retrieval:\*\* Combination of normalized dense and original-script BM25 scores.

4\. \*\*Adaptive Hybrid Retrieval:\*\* Query-dependent lexical weighting based on lexical coverage.

5\. \*\*Method D – Transliteration-Augmented Hybrid Retrieval:\*\* Combination of multilingual dense similarity and BM25 scores calculated from ITRANS-transliterated text.



\## Dataset



The experiments use the IndicMSMARCO resource associated with IndicRAGSuite.



\*\*Official dataset:\*\*  

https://huggingface.co/datasets/ai4bharat/Indic-Rag-Suite



The aligned pilot subset contains:



\- 999 aligned query identifiers.

\- 13 language versions per aligned identifier.

\- 699 training identifiers.

\- 150 validation identifiers.

\- 150 test identifiers.

\- Nine ordered query-language/document-language evaluation pairs.



The test evaluation uses 150 queries and 150 candidate passages per language pair.



Raw dataset files are not included in this repository. Users should obtain the dataset from its official source and follow its applicable licence and terms of use.



\## Repository Structure



```text

Multilingual-RAG-Research/

│

├── configs/

├── data/

├── notebooks/

├── results/

│   └── metrics/

│

├── src/

│   ├── audit\_all\_language\_alignment.py

│   ├── audit\_indicmsmarco.py

│   ├── baseline\_bm25.py

│   ├── baseline\_dense.py

│   ├── baseline\_hybrid.py

│   ├── build\_aligned\_dataset.py

│   ├── compare\_baselines.py

│   ├── hybrid\_diagnostics.py

│   ├── method\_d\_transliteration.py

│   ├── method\_d\_significance.py

│   ├── statistical\_significance.py

│   └── ...

│

├── experiment\_environment.txt

├── .gitignore

└── README.md

```



The `results/metrics/` directory contains the generated evaluation summaries, language-pair comparisons, dataset audit reports, and statistical analysis outputs.



\## Experimental Environment



The supplied environment report records the following setup:



| Component | Version / Specification |

|---|---|

| Operating System | Windows 11 Home Single Language |

| Laptop | MSI Modern 14 C12M |

| Python | 3.14.6 |

| PyTorch | 2.15.0 |

| Transformers | 5.24.0 |

| Datasets | 5.2.0 |

| Sentence Transformers | 6.3.0 |

| rank-bm25 | 0.2.2 |

| indic-transliteration | 2.3.83 |

| FAISS CPU | 1.16.0 |



These versions are taken from the supplied environment snapshot and are not independently verified as the exact versions used during every experiment.



\## Installation



Clone the repository:



```bash

git clone https://github.com/Ahmad7264/Multilingual-RAG-Research.git

cd Multilingual-RAG-Research

```



Create and activate a virtual environment:



```bash

python -m venv .venv

```



For Windows PowerShell:



```powershell

.venv\\Scripts\\Activate.ps1

```



Install the required packages:



```bash

pip install -r requirements.txt

```



The dependency file should be checked against the original experiment environment before using it for an exact reproduction.



\## Running the Experiments



Run the scripts from the repository root after preparing the required dataset files and checking the input/output paths configured in each script.



Examples:



```bash

python src/audit\_indicmsmarco.py

python src/baseline\_bm25.py

python src/baseline\_dense.py

python src/baseline\_hybrid.py

python src/method\_d\_transliteration.py

python src/method\_d\_significance.py

```



The multilingual E5 model may be downloaded from Hugging Face on its first use.



\## Evaluation Metrics



The experiments report:



\- Recall@1

\- Recall@5

\- Recall@10

\- Mean Reciprocal Rank at 10 (MRR@10)

\- Normalized Discounted Cumulative Gain at 10 (nDCG@10)



Statistical analysis includes paired cluster bootstrap confidence intervals, paired sign-flip permutation tests, and Holm correction for multiple comparisons.



\*\*Relevance-label limitation:\*\* Each query has one identified positive passage. Other candidates are unjudged, not confirmed non-relevant. The reported nDCG is therefore based on the available positive label rather than exhaustive relevance judgments.



\## Main Experimental Findings



The final aggregate comparison of the three principal retrieval configurations reports:



| Method | Recall@10 | MRR@10 | nDCG@10 |

|---|---:|---:|---:|

| Dense-only | 0.9452 | 0.8353 | 0.8616 |

| Fixed Hybrid | 0.9452 | 0.8389 | 0.8643 |

| Method D | \*\*0.9481\*\* | \*\*0.8403\*\* | \*\*0.8661\*\* |



Method D produced the highest aggregate point estimates in this comparison. However, none of the 18 planned statistical comparisons remained significant after Holm correction. The results should therefore be interpreted as small numerical differences, not as statistically established superiority.



\## Reproducibility and Limitations



\- The evaluation is limited to three Indian languages.

\- Candidate collections are restricted in size.

\- The relevance information contains one identified positive passage per query.

\- Other candidate passages are unjudged.

\- The study does not evaluate downstream answer generation or end-to-end RAG quality.

\- Exact historical dataset revision and full experiment-time environment metadata were not retained.



For new experiments, record the dataset revision, package versions, hardware, execution settings, random seeds, and output files.



\## Code Availability



The source code and experimental implementation are available in this public repository:



https://github.com/Ahmad7264/Multilingual-RAG-Research



\## Author



\*\*Md Dilshad\*\*  

Department of Computer Science and Engineering  

KL University, Andhra Pradesh, India



Corresponding author: dilshadahmad286@gmail.com



\## Citation



If you use this repository, please cite the associated research manuscript after its publication details become available.



Md Dilshad, \*Transliteration-Augmented Hybrid Retrieval for Cross-Lingual Information Retrieval in Indian Languages: A Pilot Study with Hindi, Bengali, and Telugu\*, manuscript in preparation.



\## License



This repository is distributed under the MIT License. See the `LICENSE` file for details.

