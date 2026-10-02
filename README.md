# Topic-Enriched Query Expansion for Multilingual Retrieval-Augmented Generation

**Master's Thesis | MLT26 | Practical Part**

---

## Overview

This repository contains the implementation for a Master's thesis exploring **offline query expansion via LLM-generated topic keywords** in multilingual retrieval settings. The system fine-tunes a multilingual bi-encoder retriever using keyword-enriched queries as training supervision, so that at inference time the model encodes a raw query — with no LLM call required — while its weights implicitly carry the topic-enriched semantic knowledge learned during training.

The work directly builds on and extends the **SoftQE** method (Pimpalkhute et al., 2024), which demonstrated offline knowledge distillation for query expansion using LLM-generated pseudo-documents. This thesis adapts the SoftQE framework in two key ways:

1. **Multilingual scope** — the model is trained jointly on English, German, and Slovak, rather than English only.
2. **Compact keywords instead of pseudo-documents** — a list of 5–10 topic keywords per query replaces full pseudo-documents, reducing token footprint and hallucination risk.

**Keyword prompt:** the keyword pipeline has been run with two prompts: the original (`promptv1`) and a minimal topic/context "librarian" prompt (`promptv3`, picked via the screening in `prompt_eda/`). The full pipeline (06 → 09 → 10 → 11 → 12 → 14 → 16) was re-run end to end with `promptv3`, labelled that way throughout the repo. See `PROJECT_PIPELINE.md` §5.7.

**Extension:** SoftQE itself never tested keyword lists against its own pseudo-document expansion signal — it only ever used pseudo-documents (reusing Query2doc's pre-generated English set, Wang et al., 2023). A second, parallel pipeline reproduces Query2doc's own methodology directly (same generation LLM as the keyword pipeline, to isolate expansion *type* as the only variable) across EN/DE/SK, so the keyword approach can be compared head-to-head against the field's default pseudo-document approach, in the same multilingual, low-resource-inclusive setting as the Main RQ. See `PROJECT_PIPELINE.md` §15 for the full design.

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

Due to the scale of mMARCO (~39.8M training triples), the dataset is subsampled to **50,000 training triples** (45,887 unique queries) plus **100,000 distractor passages** to maintain realistic retrieval difficulty. The official mMARCO dev set (6,969 queries per language, since mMARCO never released public test-set qrels) is split 50/50 into dev (3,484 queries) and test (3,485 queries), applied identically across languages.

The processed data used in this project is hosted on the Hugging Face Hub: [`kammartina/MA_Query_Expansion_MLT26`](https://huggingface.co/datasets/kammartina/MA_Query_Expansion_MLT26).

---

## Repository Structure

```
MA_Query_Expansion_MLT26/
├── scripts/
│   ├── 00_data_raw_eda.ipynb                    # Exploratory data analysis of raw mMARCO
│   ├── 01_subsample_dataset.py                  # Reservoir-sample mMARCO training triples
│   ├── 02_prepare_dataset.py                    # Build EN/DE JSONL from subsampled TSVs
│   ├── 03_translate_slovak.py                   # Translate EN→SK (Helsinki/NLLB/MADLAD) and build Slovak JSONL; pushed to HF
│   ├── 04_prepare_translation_for_annotation.py # Build DA annotation templates for SK translation quality
│   ├── 05_direct_assessment_analysis.py         # Score/analyze completed translation-quality annotations
│   ├── 06_generate_keywords.py                  # Generate per-query topic keywords via LLM (keyword pipeline), --prompt-version v1|v2|v3; pushed to HF
│   ├── 07_prepare_keywords_for_annotation.py    # Build annotation templates for keyword quality
│   ├── 08_keyword_quality_analysis.py           # Score/analyze completed keyword-quality annotations
│   ├── 09_build_enriched_dataset.py             # Build enriched_query = raw query + [SEP] + keywords (§6.2); pushed to HF
│   ├── 10_train_teacher.py                      # Phase 1: fine-tune teacher on enriched queries (--tag promptv3 for the promptv3 run); pushed to HF
│   ├── 11_cache_embeddings.py                   # Cache frozen teacher query/passage embeddings for Phase 2 (--tag); pushed to HF
│   ├── 12_train_student.py                      # Phase 2: distill student query encoder, 4 variants (--tag); pushed to HF
│   ├── 13_split_dev_test.py                     # Split dev 50/50 into dev+test (mMARCO test qrels not public)
│   ├── 14_build_faiss_index.py                  # Build one FAISS index per language over the eval corpus (keyword pipeline, --index-prefix for promptv3); pushed to HF
│   ├── 15_build_baseline1_index.py              # FAISS index per language, off-the-shelf encoder (Baseline 1, shared by both pipelines); pushed to HF
│   ├── 16_evaluate_dev.py                       # Dev-set ablation: Baseline 1 + 4 keyword (promptv1) + 4 keyword (promptv3) + 4 pseudo-doc variants (13 configs)
│   ├── 17_generate_pseudodocs.py                # Generate Query2doc-style pseudo-documents (pseudo-doc pipeline, §15.2); pushed to HF
│   ├── 18_prepare_pseudodocs_for_annotation.py  # Build self-review annotation templates for pseudo-doc quality
│   ├── 19_pseudodoc_quality_analysis.py         # Score/analyze completed pseudo-doc quality self-review
│   ├── 20_build_enriched_pseudodoc_dataset.py   # Build enriched_query = raw query + [SEP] + pseudo-document (§15.3); pushed to HF
│   ├── 21_train_teacher_pseudodoc.py            # Phase 1 (pseudo-doc pipeline): fine-tune teacher; pushed to HF
│   ├── 22_cache_embeddings_pseudodoc.py         # Cache frozen pseudo-doc teacher embeddings for Phase 2; pushed to HF
│   ├── 23_train_student_pseudodoc.py            # Phase 2 (pseudo-doc pipeline): distill student, 4 variants; pushed to HF
│   ├── 24_build_faiss_index_pseudodoc.py        # Build one FAISS index per language over the eval corpus (pseudo-doc pipeline); pushed to HF
│   ├── 25_evaluate_test.py                      # Final test-set evaluation, both pipelines vs. Baseline 1 (run once, --confirm)
│   └── utils/
│       └── data_utils.py                        # Shared loaders and JSONL writers
├── prompt_eda/                                  # Keyword-prompt screening (promptv1/promptv2/promptv3): lexical statistics + simulated retrieval; each subfolder has its own README
├── visualization_eval_test_sets/                # Translation-fidelity check (EN vs DE/SK dev/test queries)
├── data/                                        # Content DVC-tracked (*.dvc files in git; data itself is not) - ALL DATA PUSHED TO HF
│   ├── raw/                                     # Original downloaded mMARCO TSVs
│   ├── subsampled/                              # Main subsample: filtered TSVs + Slovak translations - IN USE
│   ├── subsampled_100K/                         # Larger pilot subsample (100K training rows) - NOT IN USE
│   ├── processed/                                # train/dev/test JSONL per language (main subsample) - IN USE
│   ├── processed_100K/                          # Final JSONL files for training (100K pilot subsample) - NOT IN USE
│   ├── keywords/                                # LLM-generated topic keywords (output of 06_*); promptv1 unsuffixed, `_promptv2` / `_promptv3` for the other prompts
│   ├── enriched/                                # enriched_query JSONL for keyword-pipeline teacher training (output of 09_*); `_promptv3` suffix for the promptv3 run
│   ├── pseudodocs/                              # LLM-generated pseudo-documents (output of 17_*)
│   └── enriched_pseudodoc/                      # enriched_query JSONL for pseudo-doc-pipeline teacher training (output of 20_*)
├── annotation/                                  # Human annotation templates, completed scores, and results (git-tracked) - PUSHED TO GITHUB
│   ├── translation_quality/                     # 3 human annotators, DA annotation for SK translation systems
│   ├── keyword_quality/                         # 2 human annotators + 1 LLM judge for keyword quality (scripts 07/08)
│   └── pseudodoc_quality/                       # Single-annotator self-review for pseudo-doc quality (scripts 18/19)
├── models/                                      # Frozen teachers + student variants, both pipelines - gitignored; PUSHED TO HF
├── cache/                                       # Cached teacher query/passage embeddings, both pipelines - gitignored; PUSHED TO HF
├── indexes/                                     # FAISS indexes, one per language per pipeline - gitignored; PUSHED TO HF
├── results/                                     # PUSHED TO GITHUB
│   ├── dev/                                     # ablation_results.json + ablation_report.md -- all 13 configs (promptv1 keyword, promptv3 keyword, pseudo-doc)
│   └── test/                                    # (not yet created) final test-set results, script 25, run once
├── logs/                                        # Run logs, git-tracked (not DVC, not HF) - PUSHED TO GITHUB
├── PROJECT_PIPELINE.md                          # Full technical specification and pipeline design in very detail
├── requirements.txt
└── pyrightconfig.json
```

---

## Pipeline Status

| Step | Script | Status |
|---|---|---|
| Dataset subsampling | `01_subsample_dataset.py` | Done |
| EN/DE JSONL preparation | `02_prepare_dataset.py` | Done |
| Slovak translation & JSONL | `03_translate_slovak.py` | Done |
| Translation-quality annotation templates | `04_prepare_translation_for_annotation.py` | Done |
| Translation-quality scoring/analysis | `05_direct_assessment_analysis.py` | Done |
| LLM keyword generation | `06_generate_keywords.py` | Done |
| Keyword-quality annotation templates | `07_prepare_keywords_for_annotation.py` | Done |
| Keyword-quality scoring/analysis | `08_keyword_quality_analysis.py` | Done |
| Enriched input construction (keyword pipeline) | `09_build_enriched_dataset.py` | Done |
| Teacher training, Phase 1 (keyword pipeline) | `10_train_teacher.py` | Done |
| Teacher embedding cache (keyword pipeline) | `11_cache_embeddings.py` | Done |
| Student distillation, 4 variants, Phase 2 (keyword pipeline) | `12_train_student.py` | Done |
| Dev/test split (shared by both pipelines) | `13_split_dev_test.py` | Done |
| FAISS indexing (keyword pipeline) | `14_build_faiss_index.py` | Done |
| Baseline 1 index (off-the-shelf, shared by both pipelines) | `15_build_baseline1_index.py` | Done |
| Dev-set ablation: Baseline 1 + 4 keyword variants (promptv1) | `16_evaluate_dev.py` | Done |
| **Keyword promptv3 re-run (full keyword pipeline, `--tag promptv3`):** | | |
| Keyword generation with promptv3 | `06_generate_keywords.py --prompt-version v3` | Done |
| Enriched input construction | `09_build_enriched_dataset.py --model eurollm-9b-instruct-2512_promptv3` | Done |
| Teacher training | `10_train_teacher.py --tag promptv3` | Done |
| Teacher embedding cache | `11_cache_embeddings.py --tag promptv3` | Done |
| Student distillation, 4 variants | `12_train_student.py --tag promptv3` | Done |
| FAISS indexing | `14_build_faiss_index.py --index-prefix faiss_promptv3` | Done |
| Dev-set ablation for promptv3 variants | `16_evaluate_dev.py` (edited) | Done — best variant is again v1 (dist-only), mean nDCG@10 0.5868 vs 0.5863 for promptv1: a near-tie |
| **Extension — pseudo-document pipeline (§15):** | | |
| Pseudo-document generation | `17_generate_pseudodocs.py` | Done |
| Pseudo-doc quality annotation templates | `18_prepare_pseudodocs_for_annotation.py` | Done |
| Pseudo-doc quality scoring/analysis | `19_pseudodoc_quality_analysis.py` | Done — 36/60 inspected pseudo-documents flagged, resource-level gradient EN<DE<SK |
| Enriched input construction (pseudo-doc pipeline) | `20_build_enriched_pseudodoc_dataset.py` | Done |
| Teacher training, Phase 1 (pseudo-doc pipeline) | `21_train_teacher_pseudodoc.py` | Done |
| Teacher embedding cache (pseudo-doc pipeline) | `22_cache_embeddings_pseudodoc.py` | Done |
| Student distillation, 4 variants, Phase 2 (pseudo-doc pipeline) | `23_train_student_pseudodoc.py` | Done |
| FAISS indexing (pseudo-doc pipeline) | `24_build_faiss_index_pseudodoc.py` | Done |
| Dev-set ablation extended to both pipelines | `16_evaluate_dev.py` (edited) | Done — all 13 configs (incl. promptv3) in `results/dev/ablation_results.json` |
| Final test-set evaluation, both pipelines, run once | `25_evaluate_test.py` | Written — not yet run (`results/test/` does not exist; requires `--confirm`). Still resolves the keyword winner from the promptv1 variants only; needs updating if promptv3 becomes the keyword pipeline of record |

---

## Evaluation

Retrieval quality is measured on per-language dev and test sets using:

- **MRR@10** — Mean Reciprocal Rank
- **nDCG@10** — Normalized Discounted Cumulative Gain
- **Recall@100** — fraction of relevant passages retrieved in top 100

Dev-set mean nDCG@10 across EN/DE/SK for each pipeline's best variant (all three pick variant 1, distillation-only): keyword promptv1 0.5863, keyword promptv3 0.5868, pseudo-doc 0.5867. Baseline 1 is far behind on DE and SK. Full tables: `results/dev/ablation_report.md`.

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

- **DVC** — data versioning for the `data/` folder only (content tracked via `.dvc` files in git; actual data stored outside the repo). `annotation/` and `logs/` are plain git-tracked, not DVC.
- **Hugging Face Hub** (`kammartina/MA_Query_Expansion_MLT26` dataset repo) — hosts large binary artifacts that don't fit git: `models/` checkpoints and `indexes/` FAISS files.
- **CodeCarbon** — tracks estimated carbon emissions (`logs/emissions.csv`), but only in the early data-prep/generation scripts (01, 02, 03, 06); dropped from script 09 onward, including all teacher/student training and evaluation scripts.

---

## Reference

> Pimpalkhute, V., Heyer, J., Yin, X., Gupta, S. (2024). **SoftQE: Learned Representations of Queries Expanded by LLMs.**
> In: Goharian, N. et al. (eds) *Advances in Information Retrieval, ECIR 2024.* LNCS, vol 14611, pp. 68–77. Springer. https://doi.org/10.1007/978-3-031-56066-8_8 — The foundational paper this thesis extends to multilingual settings.
