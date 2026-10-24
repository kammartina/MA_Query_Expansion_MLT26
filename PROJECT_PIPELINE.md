# Topic-Enriched Query Expansion for Multilingual RAG Systems
## Master's Thesis — Complete Implementation Pipeline

**Base model:** `Alibaba-NLP/gte-multilingual-base`  
**Languages:** English (EN), German (DE), Slovak (SK)  
**Dataset:** mMARCO (EN + DE from Hugging Face; SK machine-translated)  
**Core method:** SoftQE-style offline knowledge distillation (Pimpalkhute et al., 2024)  
**Goal:** Fine-tune a multilingual bi-encoder retriever using LLM-generated topic keywords as offline supervision, so that at inference time the retriever encodes only the raw query — no LLM call, no keyword concatenation — but implicitly encodes topic-enriched semantic knowledge in its embeddings.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Environment and Dependencies](#3-environment-and-dependencies)
4. [Step 1 — Dataset Preparation](#4-step-1--dataset-preparation)
5. [Step 2 — LLM Keyword Generation](#5-step-2--llm-keyword-generation)
6. [Step 3 — Enriched Input Construction](#6-step-3--enriched-input-construction)
7. [Step 4 — Phase 1: Teacher Training](#7-step-4--phase-1-teacher-training)
8. [Step 5 — Phase 2: Student Distillation (4 Variants)](#8-step-5--phase-2-student-distillation-4-variants)
9. [Step 6 — Document Indexing (FAISS)](#9-step-6--document-indexing-faiss)
10. [Step 7 — Baselines](#10-step-7--baselines)
11. [Step 8 — Evaluation](#11-step-8--evaluation)
12. [Key Design Decisions](#12-key-design-decisions)
13. [Expected Results Structure](#13-expected-results-structure)
14. [Glossary](#14-glossary)
15. [Extension — Pseudo-Document Expansion (SoftQE-style)](#15-extension--pseudo-document-expansion-softqe-style)

---

## 1. Project Overview

### What the system does

A user submits a query in English, German, or Slovak. The fine-tuned retriever encodes the raw query into a 768-dimensional dense vector using a single transformer forward pass. This vector is compared via cosine similarity against pre-indexed passage vectors in a FAISS index. The top-k most similar passages are returned and passed to an LLM for answer generation. No LLM is called during this retrieval step.

### Research questions

Dense retrieval systems often struggle with vague queries and cross-lingual alignment. Slovak, unlike English and German, is a lower-resource language with lower pre-training data coverage (European Language Equality, 2022), so gains from any technique need not be uniform across the three languages.

**Main RQ:** To what extent can synthetic contextual enrichment mitigate cross-lingual performance disparities in information retrieval across languages with varying resource levels?

- **Sub-question 1 (technical):** To what extent can a SoftQE-style, distillation-based representation learning framework effectively leverage synthetically keyword-level enriched queries to support multilingual information retrieval? — answered by the four-variant comparison on the **dev sets** (§8.3), then confirmed by the best variant vs. Baseline 1 (no fine-tuning) on the **test sets** (§10, §11.6).
- **Sub-question 2 (linguistic):** To what extent do the retrieval performance gains from synthetic contextual enrichment differ between high-resource (EN, DE) and low-resource (SK) languages? — answered by comparing the size of the (best variant − Baseline 1) delta across languages on the **test sets** (§11.6).

Together, Sub-Q1 and Sub-Q2 address the Main RQ: if the best variant improves over Baseline 1 (Sub-Q1) and that improvement is comparable — not systematically smaller — for Slovak relative to English/German (Sub-Q2), that supports synthetic enrichment as a disparity-mitigating technique rather than one that only helps already-high-resource languages.

**Extension question:** SoftQE (Pimpalkhute et al., 2024) never tested keyword lists against its own pseudo-document expansion signal — it only ever used pseudo-documents. §15 adds that comparison, in the same multilingual, low-resource-inclusive setting as the Main RQ: to what extent does the choice of enrichment representation (keyword list vs. LLM-generated pseudo-document) affect retrieval quality, and does that choice interact with resource level (e.g. an LLM asked to freely generate a passage may hallucinate more in lower-resource Slovak than one constrained to a keyword list)? This deepens Sub-Q1 (is keyword-based distillation as effective as the field's default pseudo-document approach) and Sub-Q2 (does representation choice itself carry a resource-level disparity) rather than replacing them.

### Why it is novel

- **SoftQE** (the paper this thesis builds on) demonstrated this distillation approach for English only, using full pseudo-documents as the expansion signal.
- This thesis extends SoftQE to **three languages simultaneously** (EN, DE, SK) using **keyword lists** (5–10 terms) instead of pseudo-documents.
- Keyword lists reduce token footprint and hallucination risk compared to full pseudo-documents, independent of the base model's sequence length limit.

### The core asymmetry

| Phase | Query encoder input | Passage encoder input |
|---|---|---|
| Teacher training (Phase 1) | raw query + [SEP] + keywords | passage |
| Student distillation (Phase 2) | raw query only | (frozen from Phase 1) |
| Inference | raw query only | (pre-indexed from Phase 1) |

The student encoder learns to produce, from the raw query alone, a vector that approximates the teacher's enriched-query vector. Topic knowledge is baked into the weights, not the input.

---

## 2. Repository Structure

```
MA_Query_Expansion_MLT26/
├── scripts/
│   ├── 00_data_raw_eda.ipynb                    # Exploratory analysis of raw mMARCO data
│   ├── 01_subsample_dataset.py                  # Reservoir-sample mMARCO training triples
│   ├── 02_prepare_dataset.py                    # Build EN/DE JSONL from subsampled TSVs
│   ├── 03_translate_slovak.py                   # Translate EN→SK -- candidates Helsinki-NLP/opus-mt-en-sk, NLLB-200-distilled-1.3B, NLLB-200-3.3B, MADLAD-400-7B; MADLAD-400-7B selected and build Slovak JSONL
│   ├── 04_prepare_translation_for_annotation.py # Build DA annotation templates for SK translation quality
│   ├── 05_direct_assessment_analysis.py         # Score/analyze completed translation-quality annotations
│   ├── 06_generate_keywords.py                  # Generate per-query topic keywords via LLM -- candidates EuroLLM-9B-Instruct(-2512), Qwen3-8B/14B, Qwen3.6-35B-A3B-FP8; EuroLLM-9B-Instruct-2512 selected (keyword pipeline); --prompt-version v1|v2|v3 (§5.7)
│   ├── 07_prepare_keywords_for_annotation.py    # Build annotation templates for keyword quality
│   ├── 08_keyword_quality_analysis.py           # Score/analyze completed keyword-quality annotations
│   ├── 09_build_enriched_dataset.py             # enriched_query = raw query + [SEP] + keywords (§6.2)
│   ├── 10_train_teacher.py                      # Phase 1: fine-tune teacher on keyword-enriched queries (keyword pipeline; --tag promptv3 for §5.7)
│   ├── 11_cache_embeddings.py                   # Cache frozen teacher query/passage embeddings (keyword pipeline; --tag)
│   ├── 12_train_student.py                      # Phase 2: distill student, 4 variants (keyword pipeline; --tag)
│   ├── 13_split_dev_test.py                     # Split dev 50/50 into dev+test (shared by both pipelines)
│   ├── 14_build_faiss_index.py                  # FAISS index per language, keyword-teacher passage encoder (keyword pipeline; --teacher-dir/--index-prefix for promptv3)
│   ├── 15_build_baseline1_index.py              # FAISS index per language, off-the-shelf encoder (Baseline 1, shared by both pipelines)
│   ├── 16_evaluate_dev.py                       # Dev-set ablation, 13 configs: Baseline 1 + keyword (promptv1) + keyword (promptv3, §5.7) + pseudo-doc (extended per §15.7, already run)
│   ├── 17_generate_pseudodocs.py                # (§15.2) pseudo-doc pipeline's analog of script 06 (pseudo-docs pipeline)
│   ├── 18_prepare_pseudodocs_for_annotation.py  # (§15.2) analog of script 07 - single-annotator quality review (pseudo-docs pipeline)
│   ├── 19_pseudodoc_quality_analysis.py         # (§15.2) analog of script 08 - descriptive stats, no cross-model tests (pseudo-docs pipeline)
│   ├── 20_build_enriched_pseudodoc_dataset.py   # (§15.3) analog of script 09 (pseudo-docs pipeline)
│   ├── 21_train_teacher_pseudodoc.py            # (§15.4) analog of script 10 (pseudo-docs pipeline)
│   ├── 22_cache_embeddings_pseudodoc.py         # (§15.5) analog of script 11 (pseudo-docs pipeline)
│   ├── 23_train_student_pseudodoc.py            # (§15.6) analog of script 12, 4 variants (pseudo-docs pipeline)
│   ├── 24_build_faiss_index_pseudodoc.py        # (§15.7) analog of script 14 (pseudo-docs pipeline)
│   ├── 25_evaluate_test.py                      # (§11) final test-set eval: Baseline 1 + keyword (promptv1) winner + pseudo-doc winner - already run (touches the test set once, at the very end)
│   └── utils/
│       └── data_utils.py                        # Shared loaders and JSONL writers
├── prompt_eda/                                  # Keyword-prompt screening promptv1/promptv2/promptv3 (§5.7): analyze_keywords_statistically/ (IDF/OOV, null result), analyze_keywords_semantically/ (simulated retrieval with the trained teacher), examples_prompt{v1,v2,v3}.jsonl; each subfolder has a README
├── visualization_eval_test_sets/                # Dev/test translation-fidelity check (EN vs DE/SK cosine similarity, Tukey IQR flagging; 240 of 13,938 pairs flagged)
├── data/                                        # Content DVC-tracked (*.dvc files in git; data itself is not); all data pushed to HF
│   ├── raw/                                     # Original downloaded mMARCO  from HF
│   ├── subsampled/                              # Main subsample: filtered TSVs + Slovak translations - IN USE
│   ├── subsampled_100K/                         # Larger pilot subsample (100K training rows) - NOT IN USE
│   ├── processed/                               # train/dev/test JSONL per language -- shared by both pipelines
│   ├── processed_100K/                          # Final JSONL files for training (100K pilot subsample) - NOT IN USE
│   ├── keywords/                                # LLM-generated topic keywords (script 06, keyword pipeline); unsuffixed = promptv1, `_promptv2`, `_promptv3`
│   ├── enriched/                                # keyword-enriched training queries (script 09, keyword pipeline); `_promptv3` suffix for the promptv3 run
│   ├── pseudodocs/                              # LLM-generated pseudo-documents (script 17)
│   └── enriched_pseudodoc/                      # pseudo-doc-enriched training queries (script 20)
├── annotation/                                  # Human annotation templates, completed scores, and results (git-tracked)
│   ├── translation_quality/                     # 3 human annotators (annotator1, annotator2, annotator3), DA annotation for SK translation systems
│   ├── keyword_quality/                         # 2 human annotators (annotator1, annotator2) + 1 LLM judge, for keyword quality (scripts 07/08)
│   └── pseudodoc_quality/                       # 1 annotator (self-review) for pseudo-doc quality -- completed; 36 of 60 inspected pseudo-documents flagged, with a resource-level gradient EN < DE < SK (§15.2, scripts 18/19)
├── models/                                      # Gitignored; pushed to HF
│   ├── teacher/                                 # Keyword pipeline's frozen teacher (Phase 1)
│   ├── student_v1_dist_only/ .. student_v4_warmup/          # Keyword pipeline's 4 variants (Phase 2)
│   ├── teacher_promptv3/                        # Keyword pipeline (promptv3) frozen teacher
│   ├── student_promptv3_v1_dist_only/ .. student_promptv3_v4_warmup/   # Keyword pipeline (promptv3) 4 variants
│   ├── teacher_pseudodoc/                       # Pseudo-doc pipeline's frozen teacher
│   └── student_pseudodoc_v1_dist_only/ .. student_pseudodoc_v4_warmup/   # Pseudo-doc pipeline's 4 variants
├── cache/                                       # Gitignored (*.pt); pushed to HF
│   ├── teacher_query_embeddings.pt / teacher_passage_embeddings.pt                    # keyword pipeline
│   ├── teacher_promptv3_query_embeddings.pt / teacher_promptv3_passage_embeddings.pt  # keyword pipeline (promptv3)
│   └── teacher_pseudodoc_query_embeddings.pt / teacher_pseudodoc_passage_embeddings.pt # pseudo-doc pipeline
├── indexes/                                     # Gitignored; pushed to HF
│   ├── faiss_{en,de,sk}.index / _ids.json                # shared by the 4 keyword (promptv1) variants (script 14)
│   ├── faiss_promptv3_{en,de,sk}.index / _ids.json       # shared by the 4 promptv3 keyword variants (script 14 --index-prefix)
│   ├── faiss_baseline1_{en,de,sk}.index / _ids.json      # Baseline 1 only, shared by both pipelines (script 15)
│   └── faiss_pseudodoc_{en,de,sk}.index / _ids.json      # shared by the 4 pseudo-doc variants (script 24)
├── results/
│   ├── dev/                                     # ablation_results.json, ablation_report.md, ablation_results_interpretation.txt, student_training_losses.csv, student_pseudodoc_training_losses.csv (script 16, both pipelines)
│   └── test/                                    # final_results.json, per_query_scores.json, final_report.md (script 25), final_results_interpretation.txt - touched once, at the very end
├── logs/                                        # Run logs, git-tracked (not DVC)
├── PROJECT_PIPELINE.md                          # This file
├── README.md
├── requirements.txt
└── pyrightconfig.json
```

---

## 3. Environment and Dependencies

Python 3.10, managed with a local `pip`-based virtualenv (`.venv`). Install with:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

`requirements.txt` is the single source of truth for exact/minimum versions (pinned where reproducibility matters, e.g. `torch==2.6.0+cu126`, `faiss-cpu==1.9.0`). It also covers dependencies beyond core ML/retrieval: `dvc`, `codecarbon`, and tokenizer support for the translation and keyword-generation LLMs (`sentencepiece`, `sacremoses`, `protobuf`).

- **`dvc`** — the project started out versioning all of `data/` with DVC. But this only stuck for the earlier stages and pushing into Hugging Face is in place for all the data, models, or bigger files, such as cache.
- **`codecarbon`** — used to track training-run energy/CO₂eq (`logs/emissions.csv`), but only wired into the early scripts (01, 02, 03, 06); it was dropped from script 09 onward.

**Hardware:**
- CPU: 2× AMD EPYC 7282, 16 cores each (32 physical cores, 64 logical CPUs)
- GPU: 3× NVIDIA A100 80GB PCIe (shared university server; each job pinned to a single GPU via `CUDA_VISIBLE_DEVICES`)
- RAM: 251 GiB
- OS: Linux 6.8.0 (Ubuntu-based)
- Location: Austria (Vienna)

**Base model:** `Alibaba-NLP/gte-multilingual-base`
- Backbone: encoder-only transformer (GTE architecture)
- Embedding dimension: 768
- Max sequence length: 8192 tokens
- Pooling: CLS token pooling with final L2 normalisation
- Parameters: ~305M
- Languages: over 70 (per the model card), including EN, DE, SK
- Usable via `sentence-transformers` (`trust_remote_code=True`, requires `sentence-transformers>=3.0.0`)

---

## 4. Step 1 — Dataset Preparation

### 4.1 Download mMARCO (EN and DE)

```python
from datasets import load_dataset

# English
ds_en = load_dataset("unicamp-dl/mmarco", "english")

# German
ds_de = load_dataset("unicamp-dl/mmarco", "german")
```

Each split contains: `query`, `positive_passages`, `negative_passages`

### 4.2 Slovak Dataset Creation — Machine Translation

No official Slovak mMARCO exists. Translate the English queries and passages.

**Translation with the following models:**
1. Helsinki-NLP OPUS-MT (`Helsinki-NLP/opus-mt-en-sk` on Hugging Face)
2. NLLB-200, distilled 1.3B (`facebook/nllb-200-distilled-1.3B`)
3. NLLB-200, 3.3B (`facebook/nllb-200-3.3B`)
4. MADLAD-400, 7B (`google/madlad400-7b-mt`)

**What to translate:**
- All training queries (45,887 unique queries from the 50,000-triple subsample)
- The dev queries (6,969) — mMARCO has no public test-set qrels, so this is the full pre-split dev set; it is later divided into dev (3,484) and test (3,485) by `scripts/13_split_dev_test.py` (§11.1), after translation, not before
- All passages referenced by translated queries (positive + hard negatives)
- The 100,000 distractor passages (needed to maintain realistic retrieval difficulty)

**Important:** Preserve the original `query_id` and `passage_id` mappings throughout translation so that relevance labels remain valid.

### 4.3 Hard Negatives

Hard negatives are the pre-mined `(query_id, positive_id, negative_id)` triples already in the mMARCO distribution — mined once, in English. Because `query_id`/`passage_id` mappings are preserved throughout translation (§4.2), the same `negative_id` is reused for EN, DE, and SK: each language simply looks up that ID in its own translated passage collection. No separate hard-negative mining (e.g. BM25) is needed or done for SK.

### 4.4 Output Format

Each processed file is a JSONL file where each line is one (query, positive, negative) triple:

```json
{
  "query_id": "123456",
  "query": "How can I legally work in Germany as a student?",
  "language": "en",
  "positive_passage": {
    "id": "7654321",
    "text": "International students in Germany may work up to 120 full days..."
  },
  "negative_passages": [
    {"id": "1111111", "text": "..."}
  ]
}
```

`negative_passages` holds **exactly one** entry in `train_{lang}.jsonl` (one negative per mined triple), and is an **empty array `[]`** in `dev_{lang}.jsonl` / `test_{lang}.jsonl` (no negatives are mined for evaluation splits — see `scripts/utils/data_utils.py`, `build_train_jsonl` / `build_dev_jsonl`).

Because a query can be mined into more than one triple, the same `query_id` can appear on **multiple separate lines** in `train_{lang}.jsonl`, each with its own single positive/negative pair — it is not merged into one record with multiple negatives. This is why the training subsample has 50,000 rows but only 45,887 unique queries (§4.2).

---

## 5. Step 2 — LLM Keyword Generation

### 5.1 Purpose

For every training query in EN, DE, and SK, prompt a multilingual LLM to generate 5–10 topic-related keywords. These keywords serve as the **privileged training signal** — information available only during training, not at inference time.

### 5.2 Prompt Template

Keywords are always generated **in the same language as the query**.

Implemented as a system+user chat-template prompt (`scripts/06_generate_keywords.py`), not a single flat string. For base (non-instruct) models with no chat template, the system prompt is merged into a plain completion-style prompt ending in `"Keywords:"` to prime the continuation; models without system-role support get the system prompt merged into the user turn instead.

```python
SYSTEM_PROMPT = (
    "You are a search assistant specialised in information retrieval. "
    "Your responses consist solely of comma-separated keyword lists — "
    "no explanations, no numbering, no extra text."
)

USER_TEMPLATE = (
    "Generate between 5 and 10 keywords (no more than 10, no fewer than 5) that a highly relevant document would contain for the following search query. "
    "Include synonyms and key phrases. "
    "Do NOT repeat the keywords. "
    "Output the keywords in {language} ONLY. "
    "Output ONLY the keywords separated by commas.\n\n"
    "Query: {query}"
)

# Real EN output (query_id 1052334, EuroLLM-9B-Instruct-2512):
# Query: "who sold the louisiana territory to the united states?"
# Keywords: ["napoleon bonaparte", "french government", "louisiana purchase", "united states government",
#            "american revolution", "territorial expansion", "colonial history", "new orleans",
#            "mississippi river", "treaty of paris"]

# Real DE output (same query_id, translated query):
# Query: "wer hat das gebiet von louisiana an die vereinigten staaten verkauft?"
# Keywords: ["louisiana", "louisiana-kauf", "napoleon bonaparte", "vereinigte staaten", "frankreich",
#            "1803", "louisiana purchase", "territorium", "kaufvertrag"]
```

Note for §5.4 below: the persisted `keywords` field is a JSON array of strings (as shown above), not a single comma-separated string.

### 5.3 LLM Selection

The final model was chosen empirically, via the 2-human-annotator + 1-LLM-judge quality study (§5.5). Candidates actually generated and scored, all open-weight and run locally on the university GPU server (§3) to avoid per-call API costs at the 45,887-query training scale:
- `eurollm-9b-instruct` (`utter-project/EuroLLM-9B-Instruct`)
- `eurollm-9b-instruct-2512` (`utter-project/EuroLLM-9B-Instruct-2512`, revamped post-training) — **selected**
- `qwen3-8b`, `qwen3-14b` (`Qwen/Qwen3-8B`, `Qwen/Qwen3-14B`)
- `qwen3-14b-sk` (`slovak-nlp/Qwen3-14B-sk`) and `qwen3.6-35b-a3b-fp8` — smaller side probes (SK-only and EN-only respectively), not run across all three languages

Four things were weighed when picking the model. Each one was actually checked against evidence, not just assumed:

1. **How good are the keywords in all three languages?** Every candidate's keyword lists were scored by two human annotators and an LLM judge on a 1–5 scale (§5.5), then averaged into one "composite" score per model. Higher is better:

   | Model | Composite score (1–5) |
   |---|---|
   | eurollm-9b-instruct-2512 | 4.222 |
   | qwen3-14b | 4.061 |
   | eurollm-9b-instruct | 3.992 |
   | qwen3-8b | 3.611 |

   `eurollm-9b-instruct-2512` scored highest, and a statistical test confirmed the gap to the next-best models (`qwen3-14b`, `qwen3-8b`) is real and not just noise.

2. **Does it help that EuroLLM was built specifically for European languages?** This was tested directly, and the first result was the opposite of what you'd expect: the original `eurollm-9b-instruct` actually scored *worse* than the general-purpose `qwen3-14b` on English and German. Digging into the actual generated keywords explained why (full writeup in `annotation/keyword_quality/results/eurollm_vs_qwen3_14b_explanation.txt`): it wasn't that EuroLLM misunderstood the queries — it correctly identified the right topics just as often as Qwen did. The problem was how it was being told to generate text. To stop the model from repeating itself, the generation settings forbid repeating any 3-word sequence. Instead of stopping cleanly, EuroLLM sometimes kept mutating the same word into broken variants to avoid repetition — for example, generating "stretchmarkencreased" and "stretchmarketeraphy" instead of real synonyms, or turning "hawaii" into meaningless fragments like "hawi", "hawe", "hawie". This is a generation-settings problem, not a sign that the European-focused model actually understands European languages worse. Once a newer version of the model (`eurollm-9b-instruct-2512`, with improved training) was tested, this problem mostly went away, and it beat every other model overall — so being European-focused did end up paying off, just not with the original checkpoint.

3. **Instruction-tuned model vs. a plain base model?** An "instruction-tuned" model (like all the ones actually used here) has been specifically trained to follow commands such as "output only 5 to 10 comma-separated keywords." A "base" model has no such training — it only continues text naturally and won't reliably follow instructions.

4. **Does the model reliably produce well-formed keyword lists, or does it sometimes break?** This was measured with an automatic check: scanning the generated keywords for suspiciously long, single "words" with no space or hyphen in them — a simple way to catch exactly the kind of broken, fused-together output described in point 2 above. That check found broken output in roughly 70% of German rows and 13% of English rows generated by the original `eurollm-9b-instruct`, compared to a much lower rate for `qwen3-14b`. This is the same problem described above, and it's specifically what the newer `eurollm-9b-instruct-2512` checkpoint fixed — its scores for grammatical correctness and richness of the keyword list were significantly higher than the original `eurollm-9b-instruct`'s.

**Model selected: `utter-project/EuroLLM-9B-Instruct-2512`** — it scored highest overall across all three languages, and that lead over every other tested model was statistically significant.

**Important:** Run the final keyword generation **once** and store results. This is a one-time offline operation.

### 5.4 Output Format

```json
{
  "query_id": "1052334",
  "query": "who sold the louisiana territory to the united states?",
  "language": "en",
  "keywords": ["napoleon bonaparte", "french government", "louisiana purchase", "united states government",
               "american revolution", "territorial expansion", "colonial history", "new orleans",
               "mississippi river", "treaty of paris"]
}
```

`keywords` is a JSON array of strings, not a comma-separated string. Stored as `data/keywords/keywords_{lang}_{model}.jsonl` — one file per language *and* candidate model (§5.3), e.g. `keywords_en_eurollm-9b-instruct-2512.jsonl`.

### 5.5 Quality Inspection (REQUIRED before full keywords generatino run)

Before any full keywords generation begins, conduct a manual quality inspection of first **100 keyword lists per language, per candidate model**.

Scored by **2 human annotators** (`annotator1`, `annotator2`) plus **1 LLM judge** as a third rater, each independently scoring every keyword list on the three dimensions defined precisely in `annotation/keyword_quality/dimensions.txt` (1–5 scale each):

- **Dimension 1 — Semantic Relevance:** "Do the keywords relate to the actual topic of this query?"
- **Dimension 2 — Expansion Quality:** "Do the keywords go beyond simply paraphrasing the query — adding specificity (related concepts, technical terms, subdomains) and coverage (synonyms, variant terms, multiple angles)?"
- **Dimension 3 — Linguistic Appropriateness:** "Are the keywords grammatically and lexically natural in the target language (EN / DE / SK)?"

Each dimension has its own 1–5 scoring rubric with a written anchor description at every point (e.g. for Semantic Relevance, 1 = "entirely off-topic or generic filler", 5 = "every keyword precisely targets the query's domain") — see `dimensions.txt` for the full anchor text of all three.

This inspection follows a concrete three-step pipeline, not an ad-hoc read-through:
1. **Build the spreadsheets.** `scripts/07_prepare_keywords_for_annotation.py` creates one spreadsheet (CSV) per language and per candidate model — each containing the same 100 queries (§5.5 above) with empty columns for the three scores — and saves them to `annotation/keyword_quality/templates/`.
2. **Score them.** The 2 human annotators and the LLM judge each independently fill in a score (1–5) for every query on every spreadsheet, and the completed files are saved to `annotation/keyword_quality/completed/`.
3. **Analyse the results.** `scripts/08_keyword_quality_analysis.py` reads all the completed spreadsheets and does three things:
   - Averages each model's scores across the three dimensions into one overall "composite" quality number per model (the table in §5.3).
   - Checks how consistently the two *human* annotators agreed with each other, using a standard reliability statistic (Krippendorff's α) — a high value means the scores reflect a real, shared judgement rather than one annotator's personal taste.
   - Runs a statistical test (Wilcoxon signed-rank) to check whether one model's scores are genuinely better than another's, rather than the difference being down to chance. Because many models are compared against each other at once, the test's results are adjusted ("FDR-corrected") so that running lots of comparisons doesn't make a difference look significant when it isn't.

The decision of which model to use for the full-scale keyword generation run is based directly on these results — see §5.3 for the outcome.

### 5.6 Full-Scale Generation Run

Once `eurollm-9b-instruct-2512` was selected (§5.3), it was run once over the **entire training set** — using the same `scripts/06_generate_keywords.py`, one run per language.

- **45,887 training queries × 3 languages = 137,661 keyword lists**, one output file per language: `data/keywords/keywords_{en,de,sk}_eurollm-9b-instruct-2512.jsonl`, matching §5.4's format.
- Only the training queries are covered — dev/test queries are never enriched with keywords, since keywords are only used to build the teacher's training input (§6); at inference and evaluation the model only ever sees the raw query.
- Logged to `logs/keywords_full_gen_{en,de,sk}_eurollm-9b-instruct-2512.log`.
- Pushed to the Hugging Face dataset repo (`kammartina/MA_Query_Expansion_MLT26`) incrementally as it ran, not just at the end.

### 5.7 Prompt revision (promptv3) and full re-run

After the first full keyword run (§5.6), inspecting the generated lists showed **answer leakage** under the original prompt (promptv1: "keywords a highly relevant document would contain", which for a factoid query means the answer, e.g. "napoleon bonaparte" for the Louisiana-territory query). `scripts/06_generate_keywords.py` therefore carries three prompts, selectable with `--prompt-version` and kept runnable so the comparison is reproducible (greedy decoding, so deterministic). Non-v1 outputs get a `_prompt{version}` filename suffix so they can never overwrite or resume-skip into another version's file.

| Prompt | Idea | Observed problem |
|---|---|---|
| promptv1 | Original (§5.2): terms a highly relevant document would contain, 5–10 keywords | Answer leakage on factoid queries |
| promptv2 | Structured INSTRUCTION/RULES/EXAMPLE; reframes as topic/context and forbids naming an answer | Fixes definitional queries, but on named-entity factoids the model substitutes a wrong entity instead of abstaining |
| promptv3 | Minimal and positive: "describe what this search query is about, as a librarian would file it: subject area, general concepts, common synonyms"; up to 8 keywords, no prohibition, no example | Chosen for the re-run |

```python
USER_TEMPLATE_V3 = (
    "Describe what this search query is about, as a librarian would file it: "
    "the subject area, the general concepts involved, and common synonyms for "
    "the terms in the query.\n\n"
    "Give up to 8 keywords in {language}, comma-separated.\n\n"
    "Query: {query}"
)
```

**How promptv3 was picked** (`prompt_eda/`, 100-query smoke-test window per language, same EuroLLM-9B-Instruct-2512):
- *Lexical statistics* (`analyze_keywords_statistically/`, mean IDF and OOV rate): essentially a null result for specificity, and the OOV rate is confounded (German compounds; promptv1's file predated two parsing/decoding fixes). Superseded by the next analysis because a dense bi-encoder never uses IDF.
- *Simulated retrieval* (`analyze_keywords_semantically/`): the promptv1-trained teacher encodes plain vs. enriched queries against the real teacher-encoded passage index. promptv3 had the highest nDCG@10 in EN (0.859 vs plain 0.836, promptv1 0.854, promptv2 0.852) and DE (0.779 vs 0.743 / 0.774 / 0.764). In SK plain was best (0.636) and promptv3 worst of the enriched versions (0.621). This is a screening tool on a small sample, not a substitute for the full-pipeline dev result.

**Full re-run.** The whole keyword pipeline was repeated with promptv3, as a parallel set of artefacts tagged `promptv3` (the promptv1 artefacts are untouched):

| Step | Command | Output |
|---|---|---|
| 06 | `--prompt-version v3` (per language) | `data/keywords/keywords_{lang}_eurollm-9b-instruct-2512_promptv3.jsonl` |
| 09 | `--model eurollm-9b-instruct-2512_promptv3` | `data/enriched/train_enriched_{lang}_promptv3.jsonl` (the output suffix is derived from `--model`; 0 rows trimmed) |
| 10 | `--tag promptv3` | `models/teacher_promptv3/` |
| 11 | `--tag promptv3` | `cache/teacher_promptv3_{query,passage}_embeddings.pt` |
| 12 | `--tag promptv3 --variant v1..v4` | `models/student_promptv3_v{1..4}_*/`; logged to `student_training_losses.csv` as `promptv3_v1_dist_only` etc. |
| 14 | `--teacher-dir models/teacher_promptv3/ --index-prefix faiss_promptv3` | `indexes/faiss_promptv3_{lang}.index` |
| 16 | `--configs promptv3_variant1_dist_only ..` | 4 new configs merged into `results/dev/ablation_results.json` |

**Dev-set outcome** (mean nDCG@10 across EN/DE/SK): promptv3 variant 1 (dist-only) 0.5868 is again the best of its four, ahead of v4 warmup 0.5781, v2 0.5759 and v3 0.5751. Against the promptv1 winner (0.5863) the head-to-head delta is within ±0.002 nDCG@10 in every language (EN −0.0004, DE +0.0015, SK +0.0002), with Recall@100 slightly lower in all three (−0.0006 / −0.0017 / −0.0063). So the prompt change did not move retrieval quality measurably; the choice between them is a methodological decision, not a performance one. `scripts/16_evaluate_dev.py` reports this as its own head-to-head section.

**Decision for the final evaluation:** promptv1 is the keyword prompt carried into the test-set comparison (§11.4, §15.8): "the keyword pipeline" in script 25 is the promptv1 one. The promptv3 re-run stays a dev-set-only comparison and is not evaluated on the test set. The choice is made before the test run, so the test set plays no part in it (§11.1); evaluating both and keeping the better one would turn the test set into a selection set.

---

## 6. Step 3 — Enriched Input Construction

### 6.1 Enriched Query Format and Sequence Length Check

Combine each raw query with its keyword list using the model's separator token. `keywords` is a `list[str]` (§5.4), joined into the enriched string at this step — not pre-joined beforehand. The base model has an **8192-token maximum**, so a raw query plus 5–10 keywords is very unlikely to require truncation — but the same function also enforces this length safety net inline (trimming keywords, never the query, until it fits), rather than as a separate step, and reports whether trimming was needed via its second return value:

```python
SEP_TOKEN  = "</s>"   # gte-multilingual-base tokenizer separator token
MAX_LENGTH = 8192      # base model's max sequence length

def build_enriched_query(query: str, keywords: list[str], tokenizer) -> tuple[str, bool]:
    """Join query + SEP + keywords; trim keywords (never the query) if over MAX_LENGTH.

    Returns (enriched_query, was_trimmed).
    """
    kw_list = list(keywords)
    enriched = f"{query} {SEP_TOKEN} {', '.join(kw_list)}"
    n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
    if n_tokens <= MAX_LENGTH:
        return enriched, False

    while len(kw_list) > 1:
        kw_list.pop()
        enriched = f"{query} {SEP_TOKEN} {', '.join(kw_list)}"
        n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
        if n_tokens <= MAX_LENGTH:
            break
    return enriched, True
```

**Real example** (query_id 1052334, EN, `eurollm-9b-instruct-2512` keywords — same query used throughout §5):
- Raw query: `"who sold the louisiana territory to the united states?"`
- Keywords: `["napoleon bonaparte", "french government", "louisiana purchase", "united states government", "american revolution", "territorial expansion", "colonial history", "new orleans", "mississippi river", "treaty of paris"]`
- Enriched: `"who sold the louisiana territory to the united states? </s> napoleon bonaparte, french government, louisiana purchase, united states government, american revolution, territorial expansion, colonial history, new orleans, mississippi river, treaty of paris"`


### 6.2 Persisted Output and the Teacher / Student File Split

Implemented by `scripts/09_build_enriched_dataset.py`. Rather than building the enriched query on-the-fly at training time, this step reads `data/processed/train_{lang}.jsonl` and `data/keywords/keywords_{lang}_{model}.jsonl`, joins them by `query_id`, applies §6.1, and writes the result once to `data/enriched/train_enriched_{lang}.jsonl`:

```json
{
  "query_id": "1052334",
  "enriched_query": "who sold the louisiana territory to the united states? </s> napoleon bonaparte, french government, louisiana purchase, united states government, american revolution, territorial expansion, colonial history, new orleans, mississippi river, treaty of paris",
  "language": "en",
  "positive_passage": {"id": "4507390", "text": "Q: Napoleon sold the Louisiana Territory to the United States because he A. was forced to sell the land after losing a war to the United States. B. felt that the United States would be the best. country to manage the land. C. didn't see any value in the Louisiana Territory."},
  "negative_passages": [{"id": "990618", "text": "How many people with the first name Velma have been born in the United States? From 1880 to 2015, the Social Security Administration has recorded 87,037 babies born with the first name Velma in the United States."}]
}
```

The plain `query` field is deliberately **not** duplicated into this file — nothing in Phase 1 reads it.

This creates an explicit split for the rest of the pipeline:
- **Phase 1 (teacher, §7)** trains from `data/enriched/train_enriched_{lang}.jsonl`, using `enriched_query`.
- **Phase 2 (student, §8)** trains from `data/processed/train_{lang}.jsonl`, using the plain `query` field — it never reads `data/enriched/`.
- The two files describe the same rows and are joinable by `query_id`; the embedding caches in §7.5 are keyed by `query_id` for exactly this reason.

`data/processed/` is read-only input to this step — it is never modified.

---

## 7. Step 4 — Phase 1: Teacher Training

### 7.1 What happens

The base model is fine-tuned on enriched queries to create a teacher encoder that knows how to use keyword-enriched inputs for retrieval. After training, the teacher is **frozen permanently**.

### 7.2 Training objective

**MultipleNegativesRankingLoss** (InfoNCE / in-batch negatives contrastive loss), trained on explicit (anchor, positive, negative) triples — every row supplies exactly one hard negative (§4.4):

For each (enriched_query, positive_passage, negative_passage) triple in a batch:
- The enriched query must be close to its positive passage
- The enriched query must be far from its explicit hard negative, **and** from every other passage in the batch (in-batch negatives)

Implemented with the `sentence-transformers` 5.x `Trainer` API (`scripts/10_train_teacher.py`):

```python
from datasets import Dataset
from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
from sentence_transformers.sentence_transformer import losses

model = SentenceTransformer("Alibaba-NLP/gte-multilingual-base", trust_remote_code=True)

# Load all 3 languages' enriched training data (§6.2) into one shuffled dataset of
# {anchor: enriched_query, positive: ..., negative: negative_passages[0]} triples
records = []
for lang in ["en", "de", "sk"]:
    for row in load_jsonl(f"data/enriched/train_enriched_{lang}.jsonl"):
        records.append({
            "anchor":   row["enriched_query"],
            "positive": row["positive_passage"]["text"],
            "negative": row["negative_passages"][0]["text"],
        })
train_dataset = Dataset.from_list(records).shuffle(seed=42)

train_loss = losses.MultipleNegativesRankingLoss(model)

trainer = SentenceTransformerTrainer(
    model=model,
    args=SentenceTransformerTrainingArguments(output_dir="models/teacher/", ...),  # see §7.3
    train_dataset=train_dataset,
    eval_dataset=dev_dataset,   # see dev-loss caveat in §7.3
    loss=train_loss,
)
trainer.train()
model.save("models/teacher/")
```

### 7.3 Key hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| Learning rate | 2e-5 | Standard for sentence transformer fine-tuning |
| Batch size | 64 | Larger = more in-batch negatives = stronger signal |
| Epochs | Up to 5 (ceiling), with early stopping | Trains for a max of 5 epochs, but stops early if dev loss doesn't improve for 2 consecutive epochs (`patience=2`); the best checkpoint by dev loss is kept (`load_best_model_at_end=True`) |
| Warmup + scheduler | 10% warmup, then cosine decay | HF's `lr_scheduler_type="cosine"` (`warmup_ratio=0.1`) — does linear warmup then cosine decay automatically |
| Optimizer | AdamW | `weight_decay=0.01` (Trainer default optimizer) |
| Precision | bf16 mixed precision | `bf16=True` |

**Dev-loss caveat:** keywords were only ever generated for *training* queries (§5.1) — there is no enriched dev set. Dev loss during training is computed on **plain, non-enriched** `(query, positive_passage)` pairs from `data/processed/dev_{lang}.jsonl`, using the same in-batch-negative loss. This is a sanity check against overfitting/collapse and what drives early stopping — it is **not** a faithful measure of enriched-query retrieval quality. Real MRR@10/nDCG@10 evaluation happens later (§11), once FAISS indexes exist.

**Checkpointing:** each epoch's checkpoint is pushed to the Hugging Face dataset repo as soon as it's saved (not just the final model), so a mid-training interruption only loses progress since the last epoch.

### 7.4 Language mixing in batches

All three languages are mixed in each training batch. No language-specific batches. The model learns multilingual retrieval from the shared gte-multilingual-base embedding space.

### 7.5 After training: cache embeddings

After the teacher is trained and frozen, pre-compute and store two caches (`scripts/11_cache_embeddings.py`).

**Critical: caches are keyed by `(language, id)`, not `id` alone.** Translation preserves the original mMARCO IDs (§4.2), so `query_id` and `passage_id` are **identical across EN/DE/SK** — confirmed empirically: all three languages share the exact same 45,887 query_ids and 94,842 passage_ids. Keying a cache by ID alone would silently collide across languages, with each language's embedding overwriting the previous one for the same ID — discarding 2 of every 3 languages' embeddings. Both caches are also deduplicated: each unique `(language, id)` is encoded once, not once per training row (`train_{lang}.jsonl` has 50,000 rows but only 45,887 unique query_ids per language, per §4.4).

```python
teacher = SentenceTransformer("models/teacher/")
teacher.eval()

# Cache 1: enriched query embeddings — the TARGETS the student learns to approximate.
# Collect one (language, query_id) -> enriched_query pair per language from
# data/enriched/train_enriched_{en,de,sk}.jsonl (§6.2), deduplicated, then encode once.
query_embeddings = {}
for lang in ["en", "de", "sk"]:
    for row in load_jsonl(f"data/enriched/train_enriched_{lang}.jsonl"):
        query_embeddings.setdefault((lang, row["query_id"]), row["enriched_query"])
query_embeddings = {key: teacher.encode(text, convert_to_tensor=True).cpu()
                     for key, text in query_embeddings.items()}
torch.save(query_embeddings, "cache/teacher_query_embeddings.pt")   # 45,887 x 3 = 137,661 entries

# Cache 2: passage embeddings — targets for the contrastive retrieval loss in Phase 2.
# Same (language, passage_id) keying and deduplication, from positive + negative
# passages in data/processed/train_{en,de,sk_madlad_7b}.jsonl.
passage_embeddings = {}
for lang, path in [("en", "train_en.jsonl"), ("de", "train_de.jsonl"), ("sk", "train_sk_madlad_7b.jsonl")]:
    for row in load_jsonl(f"data/processed/{path}"):
        passage_embeddings.setdefault((lang, row["positive_passage"]["id"]), row["positive_passage"]["text"])
        for neg in row["negative_passages"]:
            passage_embeddings.setdefault((lang, neg["id"]), neg["text"])
passage_embeddings = {key: teacher.encode(text, convert_to_tensor=True).cpu()
                       for key, text in passage_embeddings.items()}
torch.save(passage_embeddings, "cache/teacher_passage_embeddings.pt")   # 94,842 x 3 = 284,526 entries
```

**These caches are never updated.** They are computed once and reused across all Phase 2 experiments.

---

## 8. Step 5 — Phase 2: Student Distillation (4 Variants)

### 8.1 What happens

The student encoder is initialised from the Phase 1 teacher checkpoint. It is then trained to produce, from the **raw query alone**, an embedding that approximates the teacher's enriched-query embedding.

Training data for this phase is `data/processed/train_{lang}.jsonl` (the plain `query` field) — **not** `data/enriched/`, per the file split in §6.2. `query_id` is used to look up the corresponding cached teacher embeddings.

**Passage encoder is FROZEN throughout Phase 2.** Only the query encoder weights are updated.

### 8.2 The combined loss

```
L_total = alpha * L_dist + (1 - alpha) * L_cont
```

Where:
- `L_dist` = MSE(teacher_enriched_query_embedding, student_raw_query_embedding)
- `L_cont` = InfoNCE contrastive loss against cached passage embeddings, using **in-batch negatives**: every other row's cached positive/negative passage in the batch also counts as a negative for each anchor, not just that row's own single explicit negative — a stronger signal than one-negative-per-row, mirroring Phase 1's approach (§7.2)
- `alpha` = weighting hyperparameter, varies per variant

```python
import torch
import torch.nn.functional as F

def contrastive_loss(student_embs, pos_embs, neg_embs, temperature=0.05):
    """InfoNCE with in-batch negatives: every row's positive/negative also
    serves as a negative for every OTHER row's anchor in the batch."""
    student_n = F.normalize(student_embs, dim=-1)
    candidates = torch.cat([pos_embs, neg_embs], dim=0)          # (2B, D)
    candidates_n = F.normalize(candidates, dim=-1)
    sims = student_n @ candidates_n.T / temperature              # (B, 2B)
    labels = torch.arange(student_embs.size(0))                  # row i's positive is candidates[i]
    return F.cross_entropy(sims, labels)

def combined_loss(student_embs, teacher_query_embs, pos_embs, neg_embs, alpha):
    l_dist = F.mse_loss(student_embs, teacher_query_embs)
    l_cont = contrastive_loss(student_embs, pos_embs, neg_embs)
    return alpha * l_dist + (1 - alpha) * l_cont
```

### 8.3 The four training variants

This four-variant setup — including the specific alpha values and the warm-up schedule below — reproduces the ablation design of the original SoftQE paper (Pimpalkhute et al., 2024), the paper this thesis builds on (§1, §12). SoftQE ran this same comparison for English-only, pseudo-document-based distillation; here it is run in this thesis's multilingual (EN/DE/SK), keyword-based setting instead, so the four-way comparison also tests whether SoftQE's original finding (that the warm-up variant wins) still holds under a different expansion representation and across languages of varying resource level.

All four variants are trained and evaluated. Results across variants on the **dev sets** answer Sub-question 1 (which training objective is most effective). Results of the best variant against Baseline 1 on the **test sets**, compared across languages, answer Sub-question 2 and, together with Sub-question 1, the Main Research Question (see "Research questions" in §1).

#### Variant 1 — Distillation Only (alpha = 1.0 throughout)

`alpha = 1.0` means the combined loss formula (§8.2) reduces entirely to `L_dist` — the contrastive/retrieval loss `L_cont` is multiplied by `(1 - alpha) = 0`, so it contributes nothing to training. The student only ever gets one instruction: "make your raw-query embedding look like the teacher's enriched-query embedding." It is never shown a positive or negative passage, so it never practises telling a relevant document apart from an irrelevant one. This variant exists to isolate that specific failure mode: it should copy the teacher's representations well, but is expected to retrieve poorly, because copying a representation and being able to rank documents by it are not the same skill.

```python
# alpha = 1.0 always: only L_dist is active, no contrastive loss
# The student learns to align with teacher embeddings but receives
# NO retrieval signal from passages.
# Expected result: poor retrieval — model cannot discriminate relevant
# from irrelevant passages because it was never trained to do so.
VARIANT = "v1_dist_only"
ALPHA_SCHEDULE = "constant"
ALPHA = 1.0
```

#### Variant 2 — Contrastive Only (alpha = 0.0 throughout)

The mirror image of Variant 1: `alpha = 0.0` zeroes out `L_dist` entirely, so the student never sees the teacher's enriched embeddings as a training target at all — only the retrieval loss `L_cont` is active. This is exactly what standard dense-retriever fine-tuning on mMARCO looks like, with no keyword knowledge involved anywhere. It matters most as a **baseline within Phase 2**: since every other variant is identical except for how much distillation signal is mixed in, the gap between this variant and whichever variant wins (§8.3 above) is a direct measurement of what keyword distillation actually contributes.

```python
# alpha = 0.0 always: only L_cont is active, no distillation loss.
# This is standard multilingual bi-encoder fine-tuning on mMARCO.
# No keyword knowledge is distilled.
# This variant serves as the PRIMARY COMPARISON POINT within the
# four-variant ablation: everything above this in performance =
# the contribution of keyword distillation.
VARIANT = "v2_cont_only"
ALPHA_SCHEDULE = "constant"
ALPHA = 0.0
```

#### Variant 3 — Combined Fixed (alpha = 0.2 throughout)

Both losses are active together, for the entire training run, with a fixed 20%/80% weighting favouring retrieval (`L_dist` weight 0.2, `L_cont` weight 0.8). Unlike Variants 1 and 2, the student is asked to do both things — imitate the teacher *and* learn to rank passages — from the very first training step. The open question this variant tests: is a constant blend of both signals enough, or does the model need to properly align with the teacher first, before retrieval training is layered on top?

```python
# alpha = 0.2 always: both losses active from the start.
# L_dist gets weight 0.2, L_cont gets weight 0.8.
# Expected result: better than variants 1 and 2, but worse than
# variant 4, because alignment never fully establishes before
# contrastive training takes over.
VARIANT = "v3_combined_fixed"
ALPHA_SCHEDULE = "constant"
ALPHA = 0.2
```

#### Variant 4 — Warm-up then Combined (PROPOSED METHOD)

This variant answers the question Variant 3 raises, by testing "align first, then blend" directly: for the first 3 epochs, `alpha = 1.0` — exactly like Variant 1, pure distillation, no retrieval signal — so the student first learns to reproduce the teacher's keyword-informed embeddings with nothing else competing for its attention. Only then, for the remaining epochs, does `alpha` drop to 0.2 and retrieval training (`L_cont`) switch on — the same fixed blend as Variant 3, but now starting from a student that already has a good, teacher-aligned representation instead of the base model's original one. This is the thesis's proposed method, expected to outperform all three other variants precisely because it doesn't force the model to learn "imitate the teacher" and "rank passages" simultaneously from a cold start.

```python
# Epochs 1-3: alpha = 1.0 (distillation only — establish alignment)
# Epochs 4-6: alpha = 0.2 (combined — refine for retrieval)
# Expected result: BEST overall performance.
# Phase A establishes strong embedding alignment with teacher.
# Phase B activates retrieval discrimination starting from good alignment.
VARIANT = "v4_warmup"
ALPHA_SCHEDULE = "warmup"
WARMUP_EPOCHS = 3
WARMUP_ALPHA = 1.0
COMBINED_ALPHA = 0.2
```

### 8.4 Training loop structure

A plain PyTorch loop (`scripts/12_train_student.py`), not `SentenceTransformerTrainer` — the Trainer API assumes every loss input is text the model encodes itself, but here the target/positive/negative embeddings are pre-computed vectors looked up by `(language, id)`, not text, which breaks that assumption. The passage encoder is **never instantiated at all** in this script — its outputs are already cached (§7.5), so there is nothing to run it live on; only the student's query encoder does a live forward+backward pass, every step.

```python
def train_student(variant: str, total_epochs: int = 6, lr: float = 2e-5, batch_size: int = 64):
    cfg = VARIANTS[variant]   # {"schedule": ..., "alpha": ...} or the warmup variant's params

    student = SentenceTransformer("models/teacher/")   # initialise from frozen teacher (also the starting weights)

    # Cached teacher targets, keyed by (language, id) -- see §7.5
    teacher_query_cache = torch.load("cache/teacher_query_embeddings.pt")
    teacher_passage_cache = torch.load("cache/teacher_passage_embeddings.pt")

    records = load_train_records()   # from data/processed/train_{lang}.jsonl; passage TEXT is
                                      # never needed here, only positive/negative passage IDs

    optimizer = torch.optim.AdamW(student.parameters(), lr=lr, weight_decay=0.01)

    for epoch in range(total_epochs):
        current_alpha = get_alpha(cfg, epoch)  # constant, or warmup_alpha/combined_alpha by epoch

        for batch in batches(records, batch_size, seed=1000 + epoch):
            queries = [r["query"] for r in batch]

            # model.encode() runs under no_grad() internally and cannot be used for
            # training -- a manual preprocess() + forward pass is needed for gradients
            student_embs = encode_with_grad(student, queries)

            target_embs = torch.stack([teacher_query_cache[(r["language"], r["query_id"])] for r in batch])
            pos_embs    = torch.stack([teacher_passage_cache[(r["language"], r["pos_id"])] for r in batch])
            neg_embs    = torch.stack([teacher_passage_cache[(r["language"], r["neg_id"])] for r in batch])

            l_dist = F.mse_loss(student_embs, target_embs)
            l_cont = contrastive_loss(student_embs, pos_embs, neg_embs)   # in-batch negatives, §8.2
            loss = current_alpha * l_dist + (1 - current_alpha) * l_cont

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        # No dev-set evaluation here: unlike Phase 1 (§7.3), there is no dev-loss proxy
        # available (dev queries/passages were never cached -- §7.5 covers training data
        # only), and real MRR@10/nDCG@10 needs a FAISS index that doesn't exist until §9/§11.
        # Each variant trains its full fixed schedule, with no early stopping, and the final
        # epoch is what gets saved -- a fair ablation needs identical training budgets across
        # the four variants, not variable ones.
        log_epoch_result(variant, epoch, total_epochs, current_alpha, l_dist, l_cont, loss)  # -> results/dev/student_training_losses.csv

        # Each epoch's checkpoint is pushed to the HF dataset repo, then deleted locally
        push_checkpoint_to_hf(student, variant, epoch)

    student.save(f"models/student_{variant}/")
    push_final_model_to_hf(student, variant)
```

### 8.5 Training monitoring

Every epoch, one row is appended to `results/dev/student_training_losses.csv` — a single file shared across all four variant runs, so they end up directly comparable rather than scattered across separate log files:

- `variant`, `epoch`, `total_epochs`, `alpha` — which run and configuration this row belongs to
- `L_dist` — is the student moving closer to the teacher's enriched-query embeddings?
- `L_cont` — is the model learning to discriminate passages, using in-batch negatives (§8.2)?
- `L_total` — the combined, alpha-weighted loss actually being optimised

There is no dev-set MRR@10/nDCG@10 monitored during Phase 2 training (see the no-dev-set-evaluation note in §8.4) — real retrieval-quality comparison across the four variants happens later, on the dev sets, once FAISS indexes exist (§9, §11).

If `L_dist` does not decrease substantially during Variant 1 or the warmup phase of Variant 4, this indicates that the model lacks sufficient capacity for the distillation objective, and must be documented.

---

## 9. Step 6 — Document Indexing (FAISS)

### 9.1 What happens

The frozen **Phase 1 teacher passage encoder** encodes every passage in the same per-language collection established in §2/§4: `data/subsampled/{lang}/*_collection.tsv`, exactly 201,642 passages per language (all positive/hard-negative passages referenced anywhere in the pipeline, plus the 100,000 distractors). These are stored in flat inner-product FAISS indexes (`faiss.IndexFlatIP`), one per language, so search is exact, not approximate nearest-neighbour.

Because all four student variants share the same frozen passage encoder from Phase 1, **the indexes are built once and reused across all experiments** — only the query side differs per variant at evaluation time.

### 9.2 Building the index

```python
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

def load_collection(path: str) -> tuple[list, list]:
    """Read a passage TSV (id \\t text). Returns (ids, texts)."""
    ids, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            pid, text = line.rstrip("\n").split("\t", 1)
            ids.append(pid)
            texts.append(text)
    return ids, texts

def build_faiss_index(collection_path, encoder, index_path, batch_size=256):
    ids, texts = load_collection(collection_path)

    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size)):
        batch = texts[i:i+batch_size]
        # encoder.encode() already runs under no_grad internally -- no separate
        # torch.no_grad() wrapper needed (same point as §8.4's encode_with_grad note)
        embs = encoder.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
        all_embeddings.append(embs)

    all_embeddings = np.vstack(all_embeddings).astype("float32")

    # Inner product index. gte-multilingual-base's own pipeline already L2-normalizes
    # its output (verified: cached embedding norms are ~1.0), so inner product is
    # already equivalent to cosine similarity here -- normalize_embeddings=True above
    # is a harmless safety net, not strictly load-bearing.
    d = all_embeddings.shape[1]  # 768
    index = faiss.IndexFlatIP(d)
    index.add(all_embeddings)

    faiss.write_index(index, index_path)
    with open(index_path.replace(".index", "_ids.json"), "w") as f:
        json.dump(ids, f)

teacher = SentenceTransformer("models/teacher/", trust_remote_code=True)
teacher.eval()
build_faiss_index("data/subsampled/en/english_collection.tsv", teacher, "indexes/faiss_en.index")
build_faiss_index("data/subsampled/de/german_collection.tsv", teacher, "indexes/faiss_de.index")
build_faiss_index("data/subsampled/sk_madlad_7b/slovak_madlad_7b_collection.tsv", teacher, "indexes/faiss_sk.index")
```

`scripts/14_build_faiss_index.py` also supports `--lang` (build a single language's index) and `--limit N` (index only the first N passages, for smoke-testing).

### 9.3 Retrieval at query time

This step does not happen in the indexing script itself — script 14 only builds and writes the index, it never queries it. Retrieval happens later, in the evaluation script (`scripts/16_evaluate_dev.py`, §11), and is **batched over an entire query set at once**, not one query at a time:

```python
def retrieve(model: SentenceTransformer, queries: dict, index: faiss.Index,
             id_map: list, batch_size: int, top_k: int) -> dict:
    """Encode all queries and search the index. Returns {query_id: [(passage_id, score), ...]}."""
    qids = list(queries.keys())
    texts = [queries[qid] for qid in qids]

    with torch.no_grad():
        query_embs = model.encode(
            texts, batch_size=batch_size,
            convert_to_numpy=True, normalize_embeddings=True,
        ).astype("float32")

    scores, indices = index.search(query_embs, top_k)

    results = {}
    for row, qid in enumerate(qids):
        results[qid] = [(id_map[idx], float(scores[row][j])) for j, idx in enumerate(indices[row])]
    return results
```

---

## 10. Step 7 — Baselines

One baseline is evaluated alongside the four student variants.

### Baseline 1 — Naive Dense Retriever (no fine-tuning)

The off-the-shelf model is loaded with no training, and its own FAISS index is built — reusing §9.2's `load_collection`/indexing logic exactly, but encoding with the untuned base model instead of the frozen teacher. A separate index is required (not reused from §9): Baseline 1's passage embeddings live in the pretrained model's own untuned space, not the Phase-1-fine-tuned teacher's space, so the two are not comparable and must be indexed separately (`scripts/15_build_baseline1_index.py`):

```python
baseline1 = SentenceTransformer("Alibaba-NLP/gte-multilingual-base", trust_remote_code=True)
baseline1.eval()

# Same collection files as §9.2 (exactly 201,642 passages per language) --
# just encoded with the untuned base model instead of the frozen teacher
build_faiss_index("data/subsampled/en/english_collection.tsv", baseline1, "indexes/faiss_baseline1_en.index")
build_faiss_index("data/subsampled/de/german_collection.tsv", baseline1, "indexes/faiss_baseline1_de.index")
build_faiss_index("data/subsampled/sk_madlad_7b/slovak_madlad_7b_collection.tsv", baseline1, "indexes/faiss_baseline1_sk.index")
```

At evaluation time, queries must also be encoded with this same off-the-shelf model (not the teacher or any student), to keep query and passage embeddings in a matching space — reusing §9.3's `retrieve()` unchanged, just pointed at the `faiss_baseline1_*` index and this model instead.

`scripts/15_build_baseline1_index.py` supports the same `--lang`/`--limit`/`--batch-size` flags as script 14 (§9.2), plus `--model-name` to override the base model if needed.

This is the **absolute performance floor**. Any improvement over this demonstrates that fine-tuning on mMARCO — and, per the Main RQ, synthetic contextual enrichment specifically — is beneficial. The ablation between training objectives (which isolates the contribution of keyword distillation specifically) is already covered by comparing Variant 4 against Variant 2 within the four-variant comparison in §8.3, so no separate baseline is needed for that.

---

## 11. Step 8 — Evaluation

### 11.1 Evaluation sets

| Set | Purpose | When used |
|---|---|---|
| Dev sets (EN, DE, SK) | Ablation study — selecting best variant | Once, after all training completes, via a separate evaluation run (`scripts/16_evaluate_dev.py`) — **not** per-epoch during training. Phase 1 does track a non-enriched dev *loss* per epoch (§7.3), but that's a different quantity used only for early stopping, not the MRR@10/nDCG@10/Recall@100 metrics this row is about |
| Test sets (EN, DE, SK) | Final evaluation — answering the research questions (§1) | Once, at the very end |

**Critical:** The test sets are used exactly once. No decisions are made based on test set results. All hyperparameter and variant selection happens on dev sets.

**Where the test set comes from:** mMARCO's real test-set relevance judgments were never publicly released — only dev has public qrels. `scripts/13_split_dev_test.py` therefore splits the original dev set 50/50 into a new dev + test pair (exactly 3,484 dev / 3,485 test rows). The split is computed once on the shared `query_id` list (identical across EN/DE/SK, since SK is a translation of the same queries) and applied identically to all three languages, so a given query lands in the same half regardless of language — keeping cross-lingual comparisons aligned. This overwrites `dev_{lang}.jsonl` and creates `test_{lang}.jsonl` in `data/processed/`.

**Dev-set ablation has already been run**, covering 13 configurations: Baseline 1, the 4 keyword-pipeline variants (§8.3, promptv1), the 4 keyword-pipeline variants re-run with promptv3 (§5.7), and 4 variants from a **second, parallel expansion pipeline** that swaps keyword lists for LLM-generated pseudo-documents — introduced properly in §15, but mentioned here because its results already appear in this section's tables. Results are in `results/dev/ablation_results.json` and `results/dev/ablation_report.md`.

### 11.2 Metrics

#### MRR@10 — Mean Reciprocal Rank

Measures how early the **first relevant passage** appears in the top 10 results. Standard metric for MS MARCO / mMARCO evaluation.

```
MRR@10 = (1/|Q|) * sum_q (1 / rank_of_first_relevant_passage_q)
         where rank = 0 if no relevant passage in top 10
```

#### nDCG@10 — Normalised Discounted Cumulative Gain

Measures quality of the **entire top 10 ranking**. Gives more credit to relevant passages ranked higher. Standard metric for BEIR and MIRACL.

```
DCG@10 = sum_{i=1}^{10} (relevance_i / log2(i+1))
nDCG@10 = DCG@10 / ideal_DCG@10
```

#### Recall@100 — Recall at rank 100

Measures what fraction of all relevant passages appear **anywhere** in the top 100. Critical for first-stage retrieval — a passage not in the top 100 can never be used for answer generation.

```
Recall@100 = (# relevant passages in top 100) / (total # relevant passages for query)
```

### 11.3 Implementation

Scored by `pytrec_eval` (the Python binding for `trec_eval`, the standard IR
scoring tool most published retrieval results are computed with), not
hand-rolled formulas. `trec_eval` has no cutoff-parameterized reciprocal-rank
measure, so MRR@k is obtained by truncating each query's ranking to its first
k results before scoring with the uncut `recip_rank` measure -- the same
method the official MS MARCO eval script uses. nDCG@k and Recall@k use
`trec_eval`'s native cutoff measures (`ndcg_cut.k`, `recall.k`) directly.

```python
import numpy as np
import pytrec_eval

def compute_metrics(results: dict, qrels: dict, k_mrr=10, k_ndcg=10, k_recall=100):
    """
    results: {query_id: [(passage_id, score), ...]} sorted by score descending
    qrels: {query_id: {passage_id: relevance_label}} where label >= 1 means relevant
    """
    qrel = {qid: rels for qid, rels in
            ((qid, {pid: rel for pid, rel in rels.items() if rel >= 1}) for qid, rels in qrels.items())
            if rels}

    run_cutoff = {qid: dict(ranked[:k_recall]) for qid, ranked in results.items() if qid in qrel}
    run_mrr = {qid: dict(ranked[:k_mrr]) for qid, ranked in results.items() if qid in qrel}

    ndcg_key, recall_key = f"ndcg_cut_{k_ndcg}", f"recall_{k_recall}"
    scores_cutoff = pytrec_eval.RelevanceEvaluator(qrel, {f"ndcg_cut.{k_ndcg}", f"recall.{k_recall}"}).evaluate(run_cutoff)
    scores_mrr = pytrec_eval.RelevanceEvaluator(qrel, {"recip_rank"}).evaluate(run_mrr)

    return {
        "MRR@10":     float(np.mean([s["recip_rank"] for s in scores_mrr.values()])),
        "nDCG@10":    float(np.mean([s[ndcg_key] for s in scores_cutoff.values()])),
        "Recall@100": float(np.mean([s[recall_key] for s in scores_cutoff.values()])),
    }
```

### 11.4 Statistical significance testing

Applies **paired t-test** (`scipy.stats.ttest_rel`) — but only in the final test-set evaluation (`scripts/25_evaluate_test.py`), not in the dev-set ablation (§11.1, `scripts/16_evaluate_dev.py`), which has no significance testing at all: variant selection there is a simple argmax over mean nDCG@10 across languages.

It's not "every pair of configurations" — exactly **3 specific pairs** are compared, per language: the keyword-pipeline's (promptv1, §5.7) dev-set winner vs. Baseline 1, the pseudo-doc-pipeline's dev-set winner (§11.1, §15) vs. Baseline 1, and the two pipeline winners against each other (the Extension question's delta, §15.8). Both "winners" are resolved programmatically from `results/dev/ablation_results.json` (same argmax-of-mean-nDCG@10 rule used for variant selection), not hardcoded, so this can't silently go stale if a dev-set re-run changes which variant wins.

What is reported per pair and language:
- **Deltas for all three metrics** (MRR@10, nDCG@10, Recall@100) — score tables plus absolute deltas, the way SoftQE and Query2doc report their comparisons.
- **A paired t-test on nDCG@10 only** — the metric the dev-set winners were selected by. That is 3 pairs × 3 languages = 9 tests, each at p < 0.05, with no multiple-comparison correction. MRR@10 and Recall@100 are reported as numbers only, without a test.

```python
import numpy as np
from scipy import stats

def paired_significance(per_query_a: dict, per_query_b: dict, metric: str, alpha: float = 0.05) -> dict:
    """Paired t-test between two configs' per-query scores on one metric, matched by query_id.
    b is passed first so t has the same sign as delta_b_minus_a (positive = b better)."""
    common_qids = sorted(set(per_query_a) & set(per_query_b))
    scores_a = [per_query_a[qid][metric] for qid in common_qids]
    scores_b = [per_query_b[qid][metric] for qid in common_qids]
    t_stat, p_value = stats.ttest_rel(scores_b, scores_a)
    mean_a, mean_b = float(np.mean(scores_a)), float(np.mean(scores_b))
    return {
        "n_queries": len(common_qids), "mean_a": mean_a, "mean_b": mean_b,
        "delta_b_minus_a": mean_b - mean_a, "t_stat": float(t_stat), "p_value": float(p_value),
        "significant_at_0.05": bool(p_value < alpha),
    }
```

If p < 0.05: report as a statistically significant difference (an improvement if the delta is positive, a decline if negative).
If p >= 0.05: report as a tendency, not a confirmed finding.

**Guarding the "touched exactly once" rule (§11.1):** `scripts/25_evaluate_test.py` refuses to run for real without an explicit `--confirm` flag — without it, it only prints the resolved plan (which configs, which winners, which output paths) and exits, without reading the test files or loading any model. It also refuses to run unless `results/dev/ablation_results.json` already has the 9 dev-set configs it selects from (Baseline 1 + 4 promptv1 keyword variants + 4 pseudo-doc variants) complete for all three languages. With `--confirm`, it creates `results/test/` and writes `final_results.json` (means per config and language, the resolved winners, the per-pair deltas and the nDCG@10 t-tests), `per_query_scores.json` (the per-query scores the t-tests are computed from) and `final_report.md` (summary tables in the same format as `results/dev/ablation_report.md`, plus one delta/t-test section per pair). The script has been run once with `--confirm` (log: `logs/25_evaluate_test.log`), resolving `variant1_dist_only` as the keyword-pipeline winner and `pseudodoc_variant1_dist_only` as the pseudo-doc-pipeline winner; its outputs are in `results/test/`.

### 11.5 Results table structure

The central empirical result is a table with this structure, produced separately for each metric:

| Configuration | EN nDCG@10 | DE nDCG@10 | SK nDCG@10 |
|---|---|---|---|
| Baseline 1 (naive, no fine-tuning) | | | |
| Variant 1 (distillation-only, keywords) | | | |
| Variant 2 (contrastive-only, keywords) | | | |
| Variant 3 (combined fixed, keywords) | | | |
| **Variant 4 (warm-up, keywords — proposed)** | | | |
| Variant 1 (distillation-only, pseudo-docs) | | | |
| Variant 2 (contrastive-only, pseudo-docs) | | | |
| Variant 3 (combined fixed, pseudo-docs) | | | |
| Variant 4 (warm-up, pseudo-docs) | | | |

Repeat for MRR@10 and Recall@100. All 9 rows are already real — the pseudo-document pipeline (§15) is implemented, and dev-set results for all 9 configurations exist in `results/dev/ablation_results.json` / `ablation_report.md` (§11.1). The final, test-set version of this table (Baseline 1 + the two pipelines' dev-selected winners only, per §11.4) is written by `scripts/25_evaluate_test.py` to `results/test/final_report.md`.

### 11.6 Delta computation for the research questions

**Sub-question 1 (technical):** the four-variant dev-set comparison (§8.3) identifies the keyword pipeline's (promptv1, §5.7) best variant; delta = keyword-pipeline winner metrics − Baseline 1 metrics (per language, per metric) on the test sets, with the paired t-test on nDCG@10 (§11.4), confirms whether the framework improves over no fine-tuning at all. This is exactly `scripts/25_evaluate_test.py`'s `("baseline1_naive", keyword_winner)` pair.

**Sub-question 2 (linguistic):** compare that same (keyword-pipeline winner − Baseline 1) delta across EN, DE, SK. If the SK delta is comparable to (not systematically smaller than) the EN/DE deltas, that indicates the enrichment benefit is not resource-level-dependent.

**Main RQ:** answered jointly by Sub-Q1 and Sub-Q2 — see "Research questions" in §1.

**Extension question:** delta = pseudo-doc-pipeline winner metrics − keyword-pipeline winner metrics (per language, per metric), computed on the test sets alongside the Main RQ deltas above (§15.8) — `scripts/25_evaluate_test.py`'s `(keyword_winner, pseudodoc_winner)` pair.

**A third, supporting delta:** the real script also computes `("baseline1_naive", pseudodoc_winner)` — the pseudo-doc-pipeline winner vs. Baseline 1, the same comparison as Sub-Q1 but for the *other* pipeline. This isn't a separate research question by itself (Sub-Q1 is specifically scoped to keyword enrichment, §1); it exists to give the pseudo-doc winner's own absolute performance context, which is what makes the Extension question's delta interpretable.

---

## 12. Key Design Decisions

### Why keyword lists, not pseudo-documents?

SoftQE (Pimpalkhute et al., 2024) uses full pseudo-documents (up to 128 tokens, per Query2doc/Wang et al., 2023 §3.1, whose pre-generated pseudo-documents SoftQE reused directly) generated by `text-davinci-003`. This thesis uses compact keyword lists (5–10 terms, ~20–40 tokens) for three reasons:

1. Keywords keep the enriched input compact and predictable in length, regardless of the base model's sequence length limit (the current base model, gte-multilingual-base, supports up to 8192 tokens.
2. Keyword lists are **less susceptible to hallucination** — a list of relevant terms is easier for an LLM to generate accurately than a coherent paragraph.
3. Keywords are **more language-neutral** — shorter, denser representations carry across languages more cleanly than full sentences with syntactic structure.

These three points were, until now, asserted rather than tested. §15 runs the pseudo-document pipeline this thesis originally chose not to pursue, turning this design decision into an empirically answered comparison (the Extension question, §1) rather than a stated preference.

**Dev-set signal (preliminary — not the final answer, §11.4):** the two pipelines' best variants are a near-total wash overall — keyword pipeline (promptv1) 0.5863 mean nDCG@10 vs. pseudo-doc pipeline 0.5867 (`results/dev/ablation_report.md`), pseudo-docs marginally ahead; the promptv3 keyword pipeline (§5.7) scores 0.5868, level with pseudo-docs. The per-language head-to-head below is the promptv1 keyword pipeline against pseudo-docs. Broken down by language, the direction flips: pseudo-docs lead in EN (+0.0019 nDCG@10) and DE (+0.0009), but keywords lead in SK (pseudo-docs −0.0016) — the one language where reason 2 (hallucination risk) predicted keywords should have an edge.

**Test-set result (§11.4, §15.8, `results/test/final_report.md`):** pseudo-doc winner − keyword winner on nDCG@10 is +0.0011 in EN (p = 0.5935, not significant), −0.0067 in DE (p = 0.008509, significant) and −0.0006 in SK (p = 0.8169, not significant). The only significant difference between the two pipelines is in DE, where keywords are ahead and the direction is reversed relative to dev; in SK the difference is not significant.

### Why same language for keywords?

Keywords are generated in the **same language as the query** (German keywords for German queries, Slovak for Slovak). This keeps the enriched training input language-internally consistent. The alternative — generating English keywords for all languages — would create a cross-lingual signal that could help or hurt; this is not explored in the current thesis scope but is noted as future work.

### Why freeze the passage encoder in Phase 2?

If the passage encoder is updated during Phase 2, the pre-computed cached passage embeddings become misaligned with the current model state. This would invalidate the cached targets and require re-computing passage embeddings after every training step, which is computationally prohibitive. More importantly, SoftQE (Pimpalkhute et al., 2024) empirically demonstrated that freezing the passage encoder improves performance (Table 5 of the paper), because it keeps the embedding space stable and ensures cached teacher representations remain valid alignment targets.

### Why initialise the student from the teacher?

Starting the student from the teacher checkpoint means the student begins Phase 2 already knowing how to produce good retrieval embeddings from enriched queries. The distillation then teaches it to approximate this behaviour from raw queries alone. Starting from the original pre-trained base model (instead of the teacher) would mean the student must learn both retrieval and alignment from scratch simultaneously, which is harder.

### Why use the mMARCO dev set for variant selection and NOT the test set?

Using the test set to compare variants would contaminate it — it would no longer represent truly unseen data. Any time a decision is made based on test set performance, the test set effectively becomes part of the training process. Dev sets exist precisely to make modelling decisions without touching the test set.

---

## 13. Expected Results Structure

### Dev set results (used for variant selection)

```python
# Expected ordering based on SoftQE findings (may differ in multilingual setting):
# Variant 4 (warmup) >= Variant 3 (combined) > Variant 2 (cont-only) >> Variant 1 (dist-only)
```

### Test set results (final reported results)

**Sub-question 1 answer:** best variant > Baseline 1 across all three languages, statistically significant difference expected for EN and DE; may be smaller or borderline for SK due to machine-translated training data.

**Sub-question 2 answer:** (best vairant − Baseline 1) deltas for EN and DE expected to be larger than for SK, reflecting lower pre-training coverage and machine-translated training data for Slovak — i.e. only partial disparity mitigation would be the likely finding, not full parity.

**Main RQ answer:** synthesised from Sub-Q1 and Sub-Q2 above — whether enrichment helps at all (Sub-Q1) and whether that help is resource-level-dependent (Sub-Q2).

---

## 14. Glossary

| Term | Meaning |
|---|---|
| bi-encoder / dual-encoder | Architecture that encodes query and passage independently, producing two separate vectors compared by cosine similarity |
| contrastive loss / InfoNCE | Loss function that brings query and positive passage vectors closer, while pushing query away from negative passage vectors |
| distillation loss / MSE | Loss function measuring the distance between teacher and student embeddings; minimised to transfer knowledge |
| alpha (α) | Scalar weighting parameter controlling the balance between distillation loss and contrastive loss |
| teacher encoder | The Phase 1 fine-tuned model, frozen after training; provides embedding targets for the student |
| student encoder | The Phase 2 model being trained; processes raw queries at inference time |
| enriched query | Raw query concatenated with LLM-generated keywords; used as input to the teacher during Phase 1 only. The student (Phase 2) never sees it as input — only the teacher's pre-cached embedding of it is used as a distillation target |
| privileged information | The keyword lists — information available only during training, not at inference time (LUPI framework) |
| FAISS | Facebook AI Similarity Search — library for fast approximate nearest-neighbour search over dense vectors |
| MRR@10 | Mean Reciprocal Rank at rank 10 — measures how early the first relevant passage appears |
| nDCG@10 | Normalised Discounted Cumulative Gain at rank 10 — measures ranking quality across the entire top 10 |
| Recall@100 | Fraction of all relevant passages appearing in the top 100 results |
| delta | The numeric difference between two metric values (e.g., best variant's nDCG@10 minus Baseline 1's nDCG@10) |
| ablation study | Systematic comparison of model variants, each with one component removed or changed, to isolate contributions |
| dev set | Development / validation set. Used two ways: (1) a non-enriched dev *loss*, checked during Phase 1 training for early stopping only (§7.3); (2) real MRR@10/nDCG@10/Recall@100 metrics for variant selection, computed once *after* training completes via a separate evaluation run (§11.1), not during training |
| test set | Held-out evaluation set — used exactly once for final reported results |
| in-domain | Same distribution as training data (mMARCO) |
| out-of-domain | Different distribution from training data (other benchmarks) — optional supplementary evaluation |
| hard negatives | Non-relevant passages that are retrieved by a strong system but annotated as non-relevant; more challenging than random negatives |
| SoftQE | Pimpalkhute et al. (2024) — the paper this thesis directly builds on; demonstrated LLM expansion distillation for English |
| Query2doc (Q2D) | Wang et al. (2023) — the paper that originated pseudo-document query expansion; SoftQE reused Q2D's released English pseudo-documents rather than generating its own. §15's generation methodology (script 17) reproduces Q2D's own reported settings directly (k=4 few-shot, temperature=1, ≤128 tokens) |
| pseudo-document | Q2D-style expansion signal: a full LLM-generated passage-length answer to the query, appended as enrichment. The original SoftQE's expansion representation; contrasted in §15 with this thesis's keyword lists |
| expansion pipeline | One complete enrichment pipeline (generation → enriched dataset → teacher → student variants → index) for a given expansion representation. "Keyword pipeline" = §5–§9; "pseudo-doc pipeline" = §15 |

---

## 15. Extension — Pseudo-Document Expansion (SoftQE-style)

**Status: implemented.** Scripts 17–24 all exist and have been run; dev-set ablation results for all 4 pseudo-doc variants already appear in `results/dev/ablation_results.json` / `ablation_report.md` (§11.1, §12). Script 25 (final test-set evaluation, §15.8, §11.4) has also been run; its outputs are in `results/test/`.

### 15.1 Motivation

SoftQE (Pimpalkhute et al., 2024) never compared keyword lists against its own pseudo-document expansion signal — it only ever used Q2D-style pseudo-documents (a full LLM-generated passage answering the query). This thesis's choice of keyword lists over pseudo-documents (§12) has so far been justified only by *a priori* reasoning (token footprint, hallucination risk, language-neutrality), never tested against the alternative. This extension runs the pseudo-document pipeline as a full parallel pipeline — mirroring the keyword pipeline variant-for-variant — so the comparison is symmetric and answers the Extension question in §1: does representation choice (keywords vs. pseudo-documents) affect retrieval quality, and does it interact with resource level across EN/DE/SK?

Everything **shared** with the keyword pipeline and reused as-is:
- The base encoder, `Alibaba-NLP/gte-multilingual-base` (unchanged architecture/hyperparameters — only the enrichment content differs)
- The dev/test split (script 13) — query-level and language-level, not expansion-type-specific
- Baseline 1 and its FAISS index (script 15) — off-the-shelf, no fine-tuning, expansion-type-agnostic
- The generation LLM, `utter-project/EuroLLM-9B-Instruct-2512` — the same model already validated for keyword quality (§5.5) is reused here rather than a different candidate, so that any quality difference observed between the two pipelines is attributable to expansion *type*, not to using a different generator

Everything the pseudo-doc pipeline needs **of its own**, and why: because the teacher is a single shared encoder used for both queries and passages (§1, "The core asymmetry"), fine-tuning it on pseudo-doc-enriched queries changes the same weights that encode passages. A pseudo-doc teacher's passage embeddings therefore differ from the keyword teacher's, even though the underlying passages are identical — so this pipeline needs its own teacher, its own cached embeddings, its own 4 student variants, and its own FAISS index. Only the generation LLM, the base architecture, and the evaluation data are shared.

### 15.2 Step 1 — Pseudo-Document Generation (script 17, analog of script 06)

For every training query in EN, DE, SK (the same queries already used for keyword generation), prompt EuroLLM-9B-Instruct-2512 to generate a pseudo-document that answers the query — reproducing Query2doc's own methodology (Wang et al., 2023, §2 "Method") directly, not a paraphrase of the summary given in SoftQE. The real instruction (`scripts/17_generate_pseudodocs.py`) is *"Write a passage of 3-5 sentences in {language} that directly and factually answers the following query, in the same style as the examples below"* (no genre specified beyond that — the few-shot examples carry most of the style), with **k=4** few-shot (query, positive_passage) pairs **randomly sampled** from the training data (seeded, for reproducibility — not hand-picked, and not simply the first N in file order), generated with **temperature=1 sampling** (also seeded) for **at most 128 tokens** — matching the paper's own reported settings exactly rather than an approximation of them. Unlike the original Q2D dataset (English-only, pre-generated by `text-davinci-003`, released as `intfloat/query2doc_msmarco`, which SoftQE reused directly rather than regenerating), this requires new generation for all three languages — there is no existing multilingual pseudo-doc dataset to reuse.

Output format, mirroring `keywords_{lang}_{model}.jsonl`:
```json
{"query_id": "123456", "query": "...", "language": "en", "pseudo_document": "..."}
```
Stored as `data/pseudodocs/pseudodocs_{lang}_eurollm-9b-instruct-2512.jsonl`.

**Quality check — lighter-weight than §5.5, deliberately:** the keyword pipeline ran a full 2-human-annotator + 1-LLM-judge study (scripts 07/08) because it was choosing *which LLM* to use. Here the LLM choice is already fixed (reused from that study), so a full second annotation study isn't testing anything new. Instead: a **single annotator** manually inspects the **first 20** generated pseudo-documents in **each** of EN, DE, SK before scaling up to the full 45,887-query generation run.

These are the *same* 20 underlying queries in all three languages, not 20 independently-chosen rows per language — the translation pipeline preserves row order, so the first 20 unique `query_id`s in `train_en.jsonl`, `train_de.jsonl`, and `train_sk_madlad_7b.jsonl` are identical (verified empirically, not assumed). This lets the single annotator compare the same 20 queries' pseudo-documents across languages directly, and script 18 checks the alignment defensively rather than assuming it silently.

Scored against `annotation/pseudodoc_quality/dimensions.txt` — the same 3 dimensions as the keyword rubric (`annotation/keyword_quality/dimensions.txt`: semantic relevance, expansion quality, linguistic appropriateness) plus a 4th, **factual accuracy**, since a free-form generated passage can hallucinate in a way a keyword list structurally cannot (e.g. the Cincinnati/Kentucky and Guillermo Guerrero/Joanne Germanotta hallucinations already observed in smoke-test output).

- **Script 18** (`18_prepare_pseudodocs_for_annotation.py`) writes the blank scoring template per language to `annotation/pseudodoc_quality/templates/`.
- **Script 19** (`19_pseudodoc_quality_analysis.py`) reads the completed CSVs from `annotation/pseudodoc_quality/completed/` (`{lang}_pseudodocs_annotated.csv`, semicolon-delimited — matching the Excel export used for annotation) and reports descriptive statistics (mean/std/median per dimension) plus every flagged example (any dimension scored ≤ 2) as citable evidence — e.g. "X/20 inspected pseudo-documents were flagged for a factual-accuracy score ≤ 2" — rather than an unquantified "looked fine". Unlike script 08, there is no inter-annotator agreement or cross-model significance testing: one annotator, one model, nothing to compare against.

**This check has now been run** (`annotation/pseudodoc_quality/results/pseudodoc_quality_report.txt`), and the result is a real yellow flag, not a clean pass: **36 of 60** inspected pseudo-documents (60%) were flagged on at least one dimension. Both the flag rate and the composite quality score move in the direction reason 2 (§12, hallucination risk) predicted — worse for lower-resource languages: EN 11/20 flagged (composite mean 3.487), DE 12/20 (3.375), SK 13/20 (3.188). Flagged examples include clear factual hallucinations (e.g. a pseudo-document for "who sold the louisiana territory to the united states?" inventing an incorrect 1810 date and reversing the France/Spain transaction direction) and cross-topic confusion (e.g. answering a query about M. Night Shyamalan with a passage about director James Wan instead). This is a preliminary, 20-query-per-language signal (§15.2's deliberate scope reduction) — not the final Extension-question answer, which comes from the test-set comparison (§11.4, §15.8; outcome in §12) — but it is independent, converging evidence for the same SK-specific pattern already seen in the dev-set ablation (§12).

This is a deliberate scope reduction, not an oversight — flag it in the thesis write-up as an asymmetry between the two pipelines' quality-control rigor (2 human annotators + 1 LLM judge × 100 queries × model comparison, vs. 1 annotator × 20 queries × no comparison).

### 15.3 Step 2 — Enriched Input Construction (script 20, analog of script 09)

Same overall approach as §6.1, substituting the pseudo-document for the keyword string — but the trimming mechanism genuinely differs, not just cosmetically: a pseudo-document is free-form prose with no list structure, so where script 09 trims *keywords* one at a time from the end, `scripts/20_build_enriched_pseudodoc_dataset.py` trims **words** one at a time instead:

```python
def build_enriched_query(query: str, pseudo_document: str, tokenizer) -> tuple[str, bool]:
    """Join query + SEP + pseudo-document; trim words from the end (never the
    query) if over MAX_LENGTH. Returns (enriched_query, was_trimmed)."""
    words = pseudo_document.split()
    enriched = f"{query} {SEP_TOKEN} {' '.join(words)}"
    n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
    if n_tokens <= MAX_LENGTH:
        return enriched, False

    while len(words) > 1:
        words.pop()
        enriched = f"{query} {SEP_TOKEN} {' '.join(words)}"
        n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
        if n_tokens <= MAX_LENGTH:
            break
    return enriched, True
```

Pseudo-documents are capped at 128 tokens at generation time (§15.2, matching Query2doc's own setting), longer than keywords but still well within `gte-multilingual-base`'s 8192-token limit — the sequence-length safety net (§6.1) is not a binding constraint here either, and this has now been confirmed empirically, not just assumed: the real EN run trimmed 0 of 50,000 rows.

Output: `data/enriched_pseudodoc/train_enriched_{lang}.jsonl`, same schema as `data/enriched/train_enriched_{lang}.jsonl` (§6.2).

### 15.4 Step 3 — Phase 1: Teacher Training (script 21, analog of script 10)

Identical training procedure to §7, reading from `data/enriched_pseudodoc/` instead of `data/enriched/`. Same hyperparameters, same contrastive objective, same language-mixing strategy. Output: `models/teacher_pseudodoc/`.

### 15.5 Step 4 — Cache Embeddings (script 22, analog of script 11)

Identical to §7.5, using the pseudo-doc teacher. Output: `cache/teacher_pseudodoc_query_embeddings.pt`, `cache/teacher_pseudodoc_passage_embeddings.pt`.

### 15.6 Step 5 — Phase 2: Student Distillation, 4 Variants (script 23, analog of script 12)

Identical to §8 — same four alpha schedules (dist-only, cont-only, combined-fixed, warmup), same combined loss, distilling from the pseudo-doc teacher instead of the keyword teacher. Output: `models/student_pseudodoc_v1_dist_only/` .. `models/student_pseudodoc_v4_warmup/`.

Running the full 4-variant ablation a second time (rather than only the keyword pipeline's winning recipe) means the pseudo-doc pipeline's own dev-set comparison can independently confirm — or contradict — whether the same alpha schedule wins under a different expansion representation. If the same variant wins in both pipelines, that strengthens confidence the warmup schedule (§8.3, Variant 4) is a genuinely robust training strategy, not an artifact of keyword-specific dynamics.

### 15.7 Step 6 — FAISS Indexing and Evaluation Integration (script 24, analog of script 14; edits to script 16)

Script 24 builds `indexes/faiss_pseudodoc_{en,de,sk}.index` / `_ids.json` from the pseudo-doc teacher's passage encoder, exactly as script 14 did for the keyword teacher.

Script 16 is then **edited, not duplicated**, so both pipelines are evaluated by identical code:
- Add 4 new `CONFIGS` entries (`pseudodoc_variant1_dist_only` .. `pseudodoc_variant4_warmup`), each pointing at its `models/student_pseudodoc_v*` path and `index_prefix="faiss_pseudodoc"`.
- Split `build_best_variant_section` so it reports **two** best-of-4 selections (keyword-pipeline winner, pseudo-doc-pipeline winner) rather than one ranking blending both pipelines' entries together.
- Add a third summary line: the head-to-head delta between the two pipelines' winners (and, if useful, between same-alpha-recipe pairs across pipelines) on the dev sets — a preview of the Extension-question comparison, finalised on the test sets in §15.8.

### 15.8 Final Test-Set Evaluation (script 25) and the Extension delta

Per §11.1's rule that test sets are touched exactly once, **script 25 runs after both pipelines' dev-set ablations are complete**. Script 25 evaluates, once: Baseline 1, the keyword-pipeline (promptv1, §5.7) winner, and the pseudo-doc-pipeline winner, on the test sets, computing MRR@10/nDCG@10/Recall@100, the deltas for every pair, and a paired t-test on nDCG@10 for every pair (§11.4).

**Extension delta:** delta = pseudo-doc-pipeline winner metrics − keyword-pipeline winner metrics (per language, per metric). Compare the size and direction of this delta between EN/DE and SK: if pseudo-docs underperform keywords disproportionately for SK, that's evidence the free-form generation in pseudo-documents hallucinates more in lower-resource Slovak — directly informing Sub-Q2 with a second, independent signal beyond the Main RQ's own (best variant − Baseline 1) comparison.

---
