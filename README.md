# Topic-Enriched Query Expansion for Multilingual Retrieval-Augmented Generation

**Master's Thesis | MLT26**

---

## Overview

This repository contains the implementation for a Master's thesis exploring **offline query expansion via LLM-generated topic keywords** in multilingual retrieval settings. The system fine-tunes a multilingual bi-encoder retriever using keyword-enriched queries as training supervision, so that at inference time the model encodes a raw query — with no LLM call required — while its weights implicitly carry the topic-enriched semantic knowledge learned during training.

The work directly builds on and extends the **SoftQE** method (Pimpalkhute et al., 2024), which demonstrated offline knowledge distillation for query expansion using LLM-generated pseudo-documents. This thesis adapts the SoftQE framework in two key ways:

1. **Multilingual scope** — the model is trained jointly on English, German, and Slovak, rather than English only.
2. **Compact keywords instead of pseudo-documents** — a list of 5–10 topic keywords per query replaces full pseudo-documents, reducing token footprint and hallucination risk, which is critical for models with a 128-token sequence limit.

---

## Main Goal

The central research question is:

> *Can a multilingual bi-encoder retriever learn to produce topic-enriched query representations from raw queries alone, by distilling knowledge from keyword-augmented training signals — and does this yield measurable retrieval gains over a baseline trained without keywords?*

The expected outcome is a student encoder that matches (or approximates) the retrieval quality of a runtime LLM-expanded system, at a fraction of the inference cost.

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
| Slovak (SK) | Machine-translated from EN via Helsinki-NLP OPUS-MT or NLLB-200 |

Due to the scale of mMARCO (~39.8M training triples), the dataset is subsampled to **2 million training triples** plus ~500K distractor passages to maintain realistic retrieval difficulty. Development sets cover ~59K queries per language.

---

## Repository Structure

```
MA_Query_Expansion_MLT26/
├── scripts/
│   ├── 00_data_raw_eda.ipynb       # Exploratory data analysis of raw mMARCO
│   ├── 01_subsample_dataset.py     # Reservoir-sample mMARCO to 2M triples
│   ├── 02_prepare_dataset.py       # Build EN/DE JSONL from subsampled TSVs
│   ├── 03_translate_slovak.py      # Translate EN→SK and build Slovak JSONL
│   └── utils/
│       └── data_utils.py           # Shared loaders and JSONL writers
├── data/                           # (not tracked in git — large files)
│   ├── raw/                        # Original downloaded mMARCO TSVs
│   ├── subsampled/                 # Filtered TSVs and Slovak translations
│   └── processed/                  # Final JSONL files for training
├── PROJECT_PIPELINE.md             # Full technical specification and pipeline design
├── requirements.txt
└── pyrightconfig.json
```

Planned scripts (04–10) covering keyword generation, enriched dataset construction, teacher training, student distillation, FAISS indexing, baselines, and evaluation are specified in `PROJECT_PIPELINE.md`.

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

[`sentence-transformers/paraphrase-multilingual-mpnet-base-v2`](https://huggingface.co/sentence-transformers/paraphrase-multilingual-mpnet-base-v2) — XLM-RoBERTa backbone, 768-dim embeddings, 128-token max length, ~278M parameters.

---

## Requirements

Python 3.10+. Install dependencies with:

```bash
pip install -r requirements.txt
```

Key packages: `torch`, `transformers`, `sentence-transformers`, `datasets`, `faiss-cpu`, `accelerate`.

---

## Reference

> Pimpalkhute et al. (2024). **SoftQE: Learned Representations of Queries Expanded by LLMs.**
> *arXiv preprint.* — The foundational paper this thesis extends to multilingual settings.
