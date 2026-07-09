# Topic-Enriched Query Expansion for Multilingual Retrieval-Augmented Generation

**Master's Thesis | MLT26 | Practical Part**

---

## Overview

This repository contains the implementation for a Master's thesis exploring **offline query expansion via LLM-generated topic keywords** in multilingual retrieval settings. The system fine-tunes a multilingual bi-encoder retriever using keyword-enriched queries as training supervision, so that at inference time the model encodes a raw query — with no LLM call required — while its weights implicitly carry the topic-enriched semantic knowledge learned during training.

The work directly builds on and extends the **SoftQE** method (Pimpalkhute et al., 2024), which demonstrated offline knowledge distillation for query expansion using LLM-generated pseudo-documents. This thesis adapts the SoftQE framework in two key ways:

1. **Multilingual scope** — the model is trained jointly on English, German, and Slovak, rather than English only.
2. **Compact keywords instead of pseudo-documents** — a list of 5–10 topic keywords per query replaces full pseudo-documents, reducing token footprint and hallucination risk.

---

## Main Goal

The central research question is:

> *To what extent can synthetic contextual enrichment mitigate cross lingual performance disparities in information retrieval across languages with varying resource levels? The main research question is further divided into two sub-questions. First, focusing on the technical aspect, to what extent can a SoftQE-style, distillation based representation learning framework effectively leverage synthetically keyword-level enriched queries to support multilingual information retrieval? Second, regarding the linguistic aspect, to what extent do the retrieval performance gain from synthetic contextual enrichment differ between high resource and low resource languages, such as Slovak? Together, these questions address how a unified retriever handles structural language differences and learning objectives during knowledge transfer.*

---

## Method

Training proceeds in two phases, following the SoftQE paradigm:

**Phase 1 — Teacher training**
The base multilingual encoder is fine-tuned on enriched queries (raw query + `[SEP]` + LLM-generated keywords) using `MultipleNegativesRankingLoss` (InfoNCE). This teaches the model to map keyword-augmented queries to passage-aligned embedding space.

**Phase 2 — Student distillation**
A student encoder (same architecture, fresh weights) is trained on raw queries only, guided by two losses:
- **MSE distillation loss** — align student embeddings to the teacher's keyword-enriched embeddings.
- **Contrastive loss** — standard in-batch negatives retrieval loss.

The passage encoder is frozen throughout Phase 2 (following the SoftQE recommendation), keeping pre-built FAISS indexes valid.

Four training variants are evaluated, differing in how the distillation–contrastive loss weight `α` is scheduled, to identify the optimal balance between keyword knowledge transfer and direct retrieval supervision.

---

## Dataset

The project uses **mMARCO** (Multilingual MARCO), a multilingual extension of MS MARCO:

| Language | Source |
|---|---|
| English (EN) | Official mMARCO subset (Hugging Face) |
| German (DE) | Official mMARCO subset (Hugging Face) |
| Slovak (SK) | Machine-translated from EN, comparing Helsinki-NLP OPUS-MT, NLLB-200 (1.3B / 3.3B), and MADLAD-400-7B |

Due to the scale of mMARCO (~39.8M training triples), the dataset is subsampled to **50,000 training triples** (~45.9K unique queries) plus **100K distractor passages** to maintain realistic retrieval difficulty. Development sets cover ~7K queries per language.

The processed data used in this project is hosted on the Hugging Face Hub: [`kammartina/MA_Query_Expansion_MLT26`](https://huggingface.co/datasets/kammartina/MA_Query_Expansion_MLT26).

---

## Repository Structure

```
MA_Query_Expansion_MLT26/
├── scripts/
│   ├── 00_data_raw_eda.ipynb                    # Exploratory data analysis of raw mMARCO
│   ├── 01_subsample_dataset.py                  # Reservoir-sample mMARCO training triples
│   ├── 02_prepare_dataset.py                    # Build EN/DE JSONL from subsampled TSVs
│   ├── 03_translate_slovak.py                   # Translate EN→SK (Helsinki/NLLB/MADLAD) and build Slovak JSONL
│   ├── 04_prepare_translation_for_annotation.py # Build DA annotation templates for SK translation quality
│   ├── 05_direct_assessment_analysis.py         # Score/analyze completed translation-quality annotations
│   ├── 06_generate_keywords.py                  # Generate per-query topic keywords via LLM
│   ├── 07_prepare_keywords_for_annotation.py    # Build annotation templates for keyword quality
│   ├── 08_keyword_quality_analysis.py           # Score/analyze completed keyword-quality annotations
│   └── utils/
│       └── data_utils.py                        # Shared loaders and JSONL writers
├── data/                                        # Content DVC-tracked (*.dvc files in git; data itself is not)
│   ├── raw/                                     # Original downloaded mMARCO TSVs
│   ├── subsampled/                              # Main subsample: filtered TSVs + Slovak translations - IN USE
│   ├── subsampled_100K/                         # Larger pilot subsample (100K training rows) - NOT IN USE
│   ├── processed/                                # Final JSONL files for training (main subsample) - IN USE
│   ├── processed_100K/                          # Final JSONL files for training (100K pilot subsample) - NOT IN USE
│   └── keywords/                                # LLM-generated topic keywords (output of 06_*)
├── annotation/                                  # Human annotation templates, completed scores, and results
│   ├── translation_quality/                     # DA annotation for SK translation systems
│   └── keyword_quality/                         # Annotation for keyword quality dimensions
├── logs/                                        # Training run logs
├── PROJECT_PIPELINE.md                          # Full technical specification and pipeline design
├── requirements.txt
└── pyrightconfig.json
```

Further scripts are coming...

---

## Pipeline Status

| Step | Script | Status |
|---|---|---|
| Dataset subsampling | `01_subsample_dataset.py` | Done |
| EN/DE JSONL preparation | `02_prepare_dataset.py` | Done |
| Slovak translation & JSONL | `03_translate_slovak.py` | In progress |
| LLM keyword generation | `04_*` | Not started |
| Enriched input construction | `05_*` | Not started |
| Teacher training | `06_*` | Not started |
| Passage embedding cache | `07_*` | Not started |
| Student distillation variants | `08_*` | Not started |
| FAISS indexing | `09_*` | Not started |
| Baselines & evaluation | `10_*` | Not started |

---

## Evaluation

Retrieval quality is measured on per-language dev and test sets using:

- **MRR@10** — Mean Reciprocal Rank
- **nDCG@10** — Normalized Discounted Cumulative Gain
- **Recall@100** — fraction of relevant passages retrieved in top 100

Final reported results use held-out test sets (touched exactly once). Variant selection uses dev sets only.

---

## Base Model

[`Alibaba-NLP/gte-multilingual-base`](https://huggingface.co/Alibaba-NLP/gte-multilingual-base) — encoder-only transformer backbone, 768-dim embeddings, supports up to 8192-token sequences, ~305M parameters. Usable via `sentence-transformers` (`trust_remote_code=True`, requires `sentence-transformers>=3.0.0`).

---

## Requirements

Python 3.10+. Install dependencies with:

```bash
pip install -r requirements.txt
```

Key packages: `torch`, `transformers`, `sentence-transformers`, `datasets`, `faiss-cpu`, `accelerate`.

---

## Tooling

- **DVC** — data versioning for the `data/`, `annotation/`, and `logs/` folders (content tracked via `.dvc` files in git; actual data stored outside the repo).
- **CodeCarbon** — being explored to track and report the estimated carbon emissions of training runs.

---

## Reference

> Pimpalkhute et al. (2024). **SoftQE: Learned Representations of Queries Expanded by LLMs.**
> *arXiv preprint.* — The foundational paper this thesis extends to multilingual settings.
