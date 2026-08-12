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
│   ├── 06_generate_keywords.py                  # Generate per-query topic keywords via LLM -- candidates EuroLLM-9B-Instruct(-2512), Qwen3-8B/14B, Qwen3.6-35B-A3B-FP8; EuroLLM-9B-Instruct-2512 selected (keyword pipeline)
│   ├── 07_prepare_keywords_for_annotation.py    # Build annotation templates for keyword quality
│   ├── 08_keyword_quality_analysis.py           # Score/analyze completed keyword-quality annotations
│   ├── 09_build_enriched_dataset.py             # enriched_query = raw query + [SEP] + keywords (§6.3)
│   ├── 10_train_teacher.py                      # Phase 1: fine-tune teacher on keyword-enriched queries (keyword pipeline)
│   ├── 11_cache_embeddings.py                   # Cache frozen teacher query/passage embeddings (keyword pipeline)
│   ├── 12_train_student.py                      # Phase 2: distill student, 4 variants (keyword pipeline)
│   ├── 13_split_dev_test.py                     # Split dev 50/50 into dev+test (shared by both pipelines)
│   ├── 14_build_faiss_index.py                  # FAISS index per language, keyword-teacher passage encoder (keyword pipeline)
│   ├── 15_build_baseline1_index.py              # FAISS index per language, off-the-shelf encoder (Baseline 1, shared by both pipelines)
│   ├── 16_evaluate_dev.py                       # Dev-set ablation for BOTH pipelines (extended per §15.7, already run)
│   ├── 17_generate_pseudodocs.py                # (§15.2) pseudo-doc pipeline's analog of script 06 (pseudo-docs pipeline)
│   ├── 18_prepare_pseudodocs_for_annotation.py  # (§15.2) analog of script 07 - single-annotator quality review (pseudo-docs pipeline)
│   ├── 19_pseudodoc_quality_analysis.py         # (§15.2) analog of script 08 - descriptive stats, no cross-model tests (pseudo-docs pipeline)
│   ├── 20_build_enriched_pseudodoc_dataset.py   # (§15.3) analog of script 09 (pseudo-docs pipeline)
│   ├── 21_train_teacher_pseudodoc.py            # (§15.4) analog of script 10 (pseudo-docs pipeline)
│   ├── 22_cache_embeddings_pseudodoc.py         # (§15.5) analog of script 11 (pseudo-docs pipeline)
│   ├── 23_train_student_pseudodoc.py            # (§15.6) analog of script 12, 4 variants (pseudo-docs pipeline)
│   ├── 24_build_faiss_index_pseudodoc.py        # (§15.7) analog of script 14 (pseudo-docs pipeline)
│   ├── 25_evaluate_test.py                      # (§11) final test-set eval, BOTH pipelines - written, not yet run (touches the test set once, at the very end)
│   └── utils/
│       └── data_utils.py                        # Shared loaders and JSONL writers
├── data/                                        # Content DVC-tracked (*.dvc files in git; data itself is not); all data pushed to HF
│   ├── raw/                                     # Original downloaded mMARCO TSVs
│   ├── subsampled/                              # Main subsample: filtered TSVs + Slovak translations - IN USE
│   ├── subsampled_100K/                         # Larger pilot subsample (100K training rows) - NOT IN USE
│   ├── processed/                               # train/dev/test JSONL per language -- shared by both pipelines
│   ├── processed_100K/                          # Final JSONL files for training (100K pilot subsample) - NOT IN USE
│   ├── keywords/                                # LLM-generated topic keywords (script 06, keyword pipeline)
│   ├── enriched/                                # keyword-enriched training queries (script 09, keyword pipeline)
│   ├── pseudodocs/                              # LLM-generated pseudo-documents (script 17)
│   └── enriched_pseudodoc/                      # pseudo-doc-enriched training queries (script 20)
├── annotation/                                  # Human annotation templates, completed scores, and results (git-tracked)
│   ├── translation_quality/                     # 3 human annotators (annotator1, annotator2, annotator3), DA annotation for SK translation systems
│   ├── keyword_quality/                         # 2 human annotators (annotator1, annotator2) + 1 LLM judge, for keyword quality (scripts 07/08)
│   └── pseudodoc_quality/                       # 1 annotator (self-review) for pseudo-doc quality -- templates only, not yet completed (§15.2, scripts 18/19)
├── models/                                      # Gitignored; pushed to HF
│   ├── teacher/                                 # Keyword pipeline's frozen teacher (Phase 1)
│   ├── student_v1_dist_only/ .. student_v4_warmup/          # Keyword pipeline's 4 variants (Phase 2)
│   ├── teacher_pseudodoc/                       # Pseudo-doc pipeline's frozen teacher
│   └── student_pseudodoc_v1_dist_only/ .. student_pseudodoc_v4_warmup/   # Pseudo-doc pipeline's 4 variants
├── cache/                                       # Gitignored (*.pt); pushed to HF
│   ├── teacher_query_embeddings.pt / teacher_passage_embeddings.pt                    # keyword pipeline
│   └── teacher_pseudodoc_query_embeddings.pt / teacher_pseudodoc_passage_embeddings.pt # pseudo-doc pipeline
├── indexes/                                     # Gitignored; pushed to HF
│   ├── faiss_{en,de,sk}.index / _ids.json                # shared by the 4 keyword variants (script 14)
│   ├── faiss_baseline1_{en,de,sk}.index / _ids.json      # Baseline 1 only, shared by both pipelines (script 15)
│   └── faiss_pseudodoc_{en,de,sk}.index / _ids.json      # shared by the 4 pseudo-doc variants (script 24)
├── results/
│   ├── dev/                                     # ablation_results.json, ablation_report.md, ablation_results_interpretation.txt, student_training_losses.csv, student_pseudodoc_training_losses.csv (script 16, both pipelines)
│   └── test/                                    # (not yet created, script 25) final_results.json - touched once, at the very end, after the so-far progress discussed with the supervisor
├── logs/                                        # Run logs, git-tracked (not DVC)
├── PROJECT_PIPELINE.md                          # This file
├── README.md
├── requirements.txt
└── pyrightconfig.json
```

---

## 3. Environment and Dependencies

```bash
# Python 3.10+
pip install torch torchvision
pip install sentence-transformers>=3.0.0
pip install transformers>=4.40.0
pip install datasets
pip install faiss-gpu   # or faiss-cpu if no GPU
pip install numpy pandas
pip install tqdm
pip install scipy       # for statistical significance testing
pip install evaluate    # Hugging Face evaluate library
```

**Hardware:** ...

**Base model:** `Alibaba-NLP/gte-multilingual-base`
- Backbone: encoder-only transformer (GTE architecture)
- Embedding dimension: 768
- Max sequence length: 8192 tokens
- Pooling: CLS token pooling with final L2 normalisation
- Parameters: ~305M
- Languages: 70+, including EN, DE, SK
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
- All training queries (~45.9K unique queries from the 50,000-triple subsample)
- The dev queries (~6,980)
- The test queries (~6,980)
- All passages referenced by translated queries (positive + hard negatives)
- The 100K distractor passages (needed to maintain realistic retrieval difficulty)

**Important:** Preserve the original `query_id` and `passage_id` mappings throughout translation so that relevance labels remain valid.

### 4.3 Hard Negatives

Hard negatives are the pre-mined `(query_id, positive_id, negative_id)` triples already in the mMARCO distribution — mined once, in English. Because `query_id`/`passage_id` mappings are preserved throughout translation (§4.2), the same `negative_id` is reused for EN, DE, and SK: each language simply looks up that ID in its own translated passage collection. No separate hard-negative mining (e.g. BM25) is needed or done for SK.

### 4.4 Output Format

Each processed file is a JSONL file where each line is:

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
    {"id": "1111111", "text": "..."},
    {"id": "2222222", "text": "..."}
  ]
}
```

---

## 5. Step 2 — LLM Keyword Generation

### 5.1 Purpose

For every training query in EN, DE, and SK, prompt a multilingual LLM to generate 5–10 topic-related keywords. These keywords serve as the **privileged training signal** — information available only during training, not at inference time.

### 5.2 Prompt Template

Keywords are always generated **in the same language as the query**.

```python
PROMPT_TEMPLATE = """Given the user query: '{query}'
List 5-10 key technical terms, concepts, and synonyms that a highly relevant answer document would contain.
Output only the keywords, separated by commas. Do not explain."""

# Example EN query:
# "How can I legally work in Germany as a student?"
# Expected output: "student visa, residence permit, Aufenthaltstitel, work permit, employment authorization, part-time work, 120-day rule, international student, Werkstudent"

# Example DE query:
# "Wie kann ich als Student legal in Deutschland arbeiten?"
# Expected output: "Studentenvisum, Aufenthaltserlaubnis, Arbeitserlaubnis, Werkstudent, Teilzeit, 120-Tage-Regelung, internationale Studierende"
```

### 5.3 LLM Selection

The specific LLM is chosen at the start of practical work based on:
- Demonstrated multilingual capability across EN, DE, SK
- Practical availability (open-source preferred to avoid API costs at scale)
- Output consistency for keyword-list format

Candidate models from the literature (Zhang et al., 2024; Chen et al., 2024):
- Mistral-7B-Instruct (strong multilingual, open-source)
- Any instruction-tuned model with verified SK capability

**Important:** Run the keyword generation **once** and store results. This is a one-time offline operation.

### 5.4 Output Format

```json
{
  "query_id": "123456",
  "query": "How can I legally work in Germany as a student?",
  "language": "en",
  "keywords": "student visa, residence permit, work permit, employment authorization, part-time work, Werkstudent, international student, 120-day rule"
}
```

Store as `data/keywords/keywords_{lang}.jsonl`.

### 5.5 Quality Inspection (REQUIRED before training)

Before any training begins, conduct a manual quality inspection of a random sample of ~100–200 keyword lists per language.

**Inspect for:**
- Semantic relevance: do the keywords reflect the conceptual domain of the query?
- Expansion quality: do they go beyond simple paraphrase of the query, covering synonyms and related technical terms?
- Linguistic appropriateness: are they grammatically appropriate in the target language?

Rather than a notebook, quality inspection runs through the human annotation pipeline in `annotation/keyword_quality/`:
- `scripts/07_prepare_keywords_for_annotation.py` builds per-language, per-model annotation CSVs into `annotation/keyword_quality/templates/`.
- Annotators score each keyword list on the three dimensions above and return completed CSVs to `annotation/keyword_quality/completed/`.
- `scripts/08_keyword_quality_analysis.py` reads the completed CSVs, computes mean scores per candidate LLM across the three dimensions, measures inter-annotator agreement (Krippendorff's α), and tests significance between models with the Wilcoxon signed-rank test.
- Decision: proceed with training or adjust prompt / LLM based on these results.

---

## 6. Step 3 — Enriched Input Construction

### 6.1 Enriched Query Format

Combine each raw query with its keyword string using the model's separator token:

```python
SEP_TOKEN = "</s>"  # gte-multilingual-base tokenizer separator token

def build_enriched_query(query: str, keywords: str) -> str:
    return f"{query} {SEP_TOKEN} {keywords}"
```

**Example:**
- Raw query: `"How can I legally work in Germany as a student?"`
- Keywords: `"student visa, residence permit, work permit, Werkstudent"`
- Enriched: `"How can I legally work in Germany as a student? </s> student visa, residence permit, work permit, Werkstudent"`

### 6.2 Sequence Length Check

The base model has an **8192-token maximum**, so a raw query plus 5–10 keywords is very unlikely to require truncation. The check is retained as a safety net rather than a binding constraint.

```python
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("Alibaba-NLP/gte-multilingual-base", trust_remote_code=True)

def check_and_truncate(query, keywords, max_length=8192):
    enriched = build_enriched_query(query, keywords)
    tokens = tokenizer(enriched, truncation=False)
    if len(tokens["input_ids"]) > max_length:
        # Truncate keywords, never the query
        # Strategy: reduce keyword list until it fits
        kw_list = keywords.split(", ")
        while len(kw_list) > 1:
            kw_list.pop()
            enriched = build_enriched_query(query, ", ".join(kw_list))
            tokens = tokenizer(enriched, truncation=False)
            if len(tokens["input_ids"]) <= max_length:
                break
    return enriched
```

Document: what percentage of enriched queries required truncation and how many keywords were removed on average (expected to be near zero given the 8192-token limit).

### 6.3 Persisted Output and the Teacher / Student File Split

Implemented by `scripts/09_build_enriched_dataset.py`. Rather than building the enriched query on-the-fly at training time, this step reads `data/processed/train_{lang}.jsonl` and `data/keywords/keywords_{lang}_{model}.jsonl`, joins them by `query_id`, applies §6.1–6.2, and writes the result once to `data/enriched/train_enriched_{lang}.jsonl`:

```json
{
  "query_id": "123456",
  "enriched_query": "How can I legally work in Germany as a student? </s> student visa, residence permit, work permit, Werkstudent",
  "language": "en",
  "positive_passage": {"id": "7654321", "text": "..."},
  "negative_passages": [{"id": "1111111", "text": "..."}]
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

**MultipleNegativesRankingLoss** (InfoNCE / in-batch negatives contrastive loss):

For a batch of (enriched_query, positive_passage) pairs:
- Each enriched query must be close to its positive passage
- Each enriched query must be far from all other passages in the batch (which serve as in-batch negatives)
- Hard negatives from mMARCO are mixed in as additional negatives

```python
from sentence_transformers import SentenceTransformer, InputExample
from sentence_transformers.losses import MultipleNegativesRankingLoss
from torch.utils.data import DataLoader

model = SentenceTransformer("Alibaba-NLP/gte-multilingual-base", trust_remote_code=True)

# train_data = rows loaded from data/enriched/train_enriched_{en,de,sk}.jsonl (§6.3)
train_examples = []
for item in train_data:  # mixed EN + DE + SK
    enriched_q = item["enriched_query"]  # precomputed by scripts/09_build_enriched_dataset.py
    pos_passage = item["positive_passage"]["text"]
    # Optionally include hard negatives explicitly
    train_examples.append(InputExample(texts=[enriched_q, pos_passage]))

train_dataloader = DataLoader(train_examples, shuffle=True, batch_size=64)
train_loss = MultipleNegativesRankingLoss(model)

model.fit(
    train_objectives=[(train_dataloader, train_loss)],
    epochs=5,
    warmup_steps=int(0.1 * len(train_dataloader) * 5),
    optimizer_params={"lr": 2e-5},
    output_path="models/teacher/",
    save_best_model=True,
    show_progress_bar=True
)
```

### 7.3 Key hyperparameters

| Parameter | Value | Notes |
|---|---|---|
| Learning rate | 2e-5 | Standard for sentence transformer fine-tuning |
| Batch size | 64 | Larger = more in-batch negatives = stronger signal |
| Epochs | 3–5 | Monitor dev set performance |
| Warmup steps | 10% of total steps | Linear warmup then constant |
| Optimizer | AdamW | weight_decay=0.01 |
| Scheduler | Linear warmup + cosine decay | |

### 7.4 Language mixing in batches

All three languages are mixed in each training batch. No language-specific batches. The model learns multilingual retrieval from the shared gte-multilingual-base embedding space.

### 7.5 After training: cache embeddings

After the teacher is trained and frozen, pre-compute and store two caches:

```python
teacher = SentenceTransformer("models/teacher/")
teacher.eval()

# Cache 1: enriched query embeddings (for all training queries)
# These are the TARGETS that the student will learn to approximate
# train_data here = data/enriched/train_enriched_{en,de,sk}.jsonl (§6.3)
query_embeddings = {}
for item in tqdm(train_data):
    enriched_q = item["enriched_query"]
    with torch.no_grad():
        emb = teacher.encode(enriched_q, convert_to_tensor=True)
    query_embeddings[item["query_id"]] = emb.cpu()

torch.save(query_embeddings, "cache/teacher_query_embeddings.pt")

# Cache 2: passage embeddings (for all training passages)
# These are used as targets for the contrastive retrieval loss in Phase 2
passage_embeddings = {}
for passage in tqdm(all_passages):
    with torch.no_grad():
        emb = teacher.encode(passage["text"], convert_to_tensor=True)
    passage_embeddings[passage["id"]] = emb.cpu()

torch.save(passage_embeddings, "cache/teacher_passage_embeddings.pt")
```

**These caches are never updated.** They are computed once and reused across all Phase 2 experiments.

---

## 8. Step 5 — Phase 2: Student Distillation (4 Variants)

### 8.1 What happens

The student encoder is initialised from the Phase 1 teacher checkpoint. It is then trained to produce, from the **raw query alone**, an embedding that approximates the teacher's enriched-query embedding.

Training data for this phase is `data/processed/train_{lang}.jsonl` (the plain `query` field) — **not** `data/enriched/`, per the file split in §6.3. `query_id` is used to look up the corresponding cached teacher embeddings.

**Passage encoder is FROZEN throughout Phase 2.** Only the query encoder weights are updated.

### 8.2 The combined loss

```
L_total = alpha * L_dist + (1 - alpha) * L_cont
```

Where:
- `L_dist` = MSE(teacher_enriched_query_embedding, student_raw_query_embedding)
- `L_cont` = InfoNCE contrastive loss against cached passage embeddings
- `alpha` = weighting hyperparameter, varies per variant

```python
import torch
import torch.nn.functional as F

def distillation_loss(student_query_emb, teacher_query_emb):
    """MSE between student raw-query embedding and teacher enriched-query embedding."""
    return F.mse_loss(student_query_emb, teacher_query_emb)

def contrastive_loss(student_query_emb, pos_passage_emb, neg_passage_embs, temperature=0.05):
    """InfoNCE loss. student_query_emb vs positive and negatives."""
    pos_sim = F.cosine_similarity(student_query_emb.unsqueeze(0), pos_passage_emb.unsqueeze(0))
    all_passage_embs = torch.cat([pos_passage_emb.unsqueeze(0), neg_passage_embs], dim=0)
    all_sims = F.cosine_similarity(student_query_emb.unsqueeze(0).expand_as(all_passage_embs), all_passage_embs)
    all_sims = all_sims / temperature
    labels = torch.zeros(1, dtype=torch.long)  # positive is at index 0
    return F.cross_entropy(all_sims.unsqueeze(0), labels)

def combined_loss(student_query_emb, teacher_query_emb, pos_passage_emb, neg_passage_embs, alpha):
    l_dist = distillation_loss(student_query_emb, teacher_query_emb)
    l_cont = contrastive_loss(student_query_emb, pos_passage_emb, neg_passage_embs)
    return alpha * l_dist + (1 - alpha) * l_cont
```

### 8.3 The four training variants

All four variants are trained and evaluated. Results across variants on the **dev sets** answer Sub-question 1 (which training objective is most effective). Results of the best variant against Baseline 1 on the **test sets**, compared across languages, answer Sub-question 2 and, together with Sub-question 1, the Main Research Question (see "Research questions" in §1).

#### Variant 1 — Distillation Only (alpha = 1.0 throughout)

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

```python
def train_student(variant: str, alpha_schedule: str, alpha: float = None,
                  warmup_epochs: int = None, warmup_alpha: float = None,
                  combined_alpha: float = None, total_epochs: int = 6):
    
    # Initialise student from teacher checkpoint
    student = SentenceTransformer("models/teacher/")
    
    # Load cached embeddings
    teacher_query_embs = torch.load("cache/teacher_query_embeddings.pt")
    teacher_passage_embs = torch.load("cache/teacher_passage_embeddings.pt")
    
    # FREEZE the passage encoder
    # Only query encoder is updated
    
    optimizer = AdamW(student.parameters(), lr=2e-5, weight_decay=0.01)
    
    for epoch in range(total_epochs):
        
        # Determine alpha for this epoch
        if alpha_schedule == "constant":
            current_alpha = alpha
        elif alpha_schedule == "warmup":
            current_alpha = warmup_alpha if epoch < warmup_epochs else combined_alpha
        
        for batch in train_dataloader:
            # Encode raw queries through student (with gradients)
            student_query_embs = student.encode(batch["queries"], convert_to_tensor=True)
            
            # Look up cached teacher embeddings (no gradients — frozen targets)
            target_query_embs = torch.stack([teacher_query_embs[qid] for qid in batch["query_ids"]])
            pos_passage_embs = torch.stack([teacher_passage_embs[pid] for pid in batch["pos_passage_ids"]])
            neg_passage_embs = [torch.stack([teacher_passage_embs[pid] for pid in neg_ids])
                               for neg_ids in batch["neg_passage_ids"]]
            
            # Compute combined loss
            loss = combined_loss(student_query_embs, target_query_embs,
                                 pos_passage_embs, neg_passage_embs, current_alpha)
            
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        
        # Evaluate on dev set after each epoch
        dev_metrics = evaluate(student, dev_data, teacher_passage_embs)
        print(f"Epoch {epoch+1} | alpha={current_alpha} | {dev_metrics}")
    
    student.save(f"models/student_{variant}/")
```

### 8.5 Training monitoring

Monitor and log per epoch:
- `L_dist` value (is the student moving closer to teacher embeddings?)
- `L_cont` value (is the model learning to discriminate passages?)
- Dev set MRR@10 and nDCG@10 for EN, DE, SK separately
- MSE between student query embeddings and teacher query embeddings (overall gap)

If `L_dist` does not decrease substantially during Variant 1 or the warmup phase of Variant 4, this indicates that the model lacks sufficient capacity — this would challenge Assumption 4 and must be documented.

---

## 9. Step 6 — Document Indexing (FAISS)

### 9.1 What happens

The frozen **Phase 1 teacher passage encoder** encodes all passages in the evaluation corpora. These are stored in FAISS approximate nearest-neighbour indexes, one per language.

Because all four student variants share the same frozen passage encoder from Phase 1, **the indexes are built once and reused across all experiments**.

### 9.2 Building the index

```python
import faiss
import numpy as np

def build_faiss_index(passages, encoder, index_path, batch_size=256):
    all_embeddings = []
    all_ids = []
    
    for i in tqdm(range(0, len(passages), batch_size)):
        batch = passages[i:i+batch_size]
        with torch.no_grad():
            embs = encoder.encode([p["text"] for p in batch],
                                  convert_to_numpy=True, normalize_embeddings=True)
        all_embeddings.append(embs)
        all_ids.extend([p["id"] for p in batch])
    
    all_embeddings = np.vstack(all_embeddings).astype("float32")
    
    # Inner product index (equivalent to cosine similarity on normalised vectors)
    d = all_embeddings.shape[1]  # 768
    index = faiss.IndexFlatIP(d)
    index.add(all_embeddings)
    
    faiss.write_index(index, index_path)
    
    # Also save the id mapping
    with open(index_path.replace(".index", "_ids.json"), "w") as f:
        json.dump(all_ids, f)

teacher = SentenceTransformer("models/teacher/")
build_faiss_index(passages_en, teacher, "indexes/faiss_en.index")
build_faiss_index(passages_de, teacher, "indexes/faiss_de.index")
build_faiss_index(passages_sk, teacher, "indexes/faiss_sk.index")
```

### 9.3 Retrieval at query time

```python
def retrieve(query: str, model: SentenceTransformer, index, id_map: list, top_k: int = 100):
    query_emb = model.encode([query], convert_to_numpy=True, normalize_embeddings=True)
    scores, indices = index.search(query_emb, top_k)
    return [(id_map[i], scores[0][j]) for j, i in enumerate(indices[0])]
```

---

## 10. Step 7 — Baselines

One baseline is evaluated alongside the four student variants.

### Baseline 1 — Naive Dense Retriever (no fine-tuning)

```python
# Simply load the off-the-shelf model, no training
baseline1 = SentenceTransformer("Alibaba-NLP/gte-multilingual-base", trust_remote_code=True)
# Note: this model uses a different passage index than the teacher
# A separate FAISS index must be built for Baseline 1
```

This is the **absolute performance floor**. Any improvement over this demonstrates that fine-tuning on mMARCO — and, per the Main RQ, synthetic contextual enrichment specifically — is beneficial. The ablation between training objectives (which isolates the contribution of keyword distillation specifically) is already covered by comparing Variant 4 against Variant 2 within the four-variant comparison in §8.3, so no separate baseline is needed for that.

---

## 11. Step 8 — Evaluation

### 11.1 Evaluation sets

| Set | Purpose | When used |
|---|---|---|
| Dev sets (EN, DE, SK) | Ablation study — selecting best variant | During training, after each epoch |
| Test sets (EN, DE, SK) | Final evaluation — answering the research questions (§1) | Once, at the very end |

**Critical:** The test sets are used exactly once. No decisions are made based on test set results. All hyperparameter and variant selection happens on dev sets.

**Where the test set comes from:** mMARCO's real test-set relevance judgments were never publicly released — only dev has public qrels. `scripts/13_split_dev_test.py` therefore splits the original dev set 50/50 into a new dev + test pair (~3,485 / ~3,484 rows each). The split is computed once on the shared `query_id` list (identical across EN/DE/SK, since SK is a translation of the same queries) and applied identically to all three languages, so a given query lands in the same half regardless of language — keeping cross-lingual comparisons aligned. This overwrites `dev_{lang}.jsonl` and creates `test_{lang}.jsonl` in `data/processed/`.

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

```python
def compute_metrics(results: dict, qrels: dict, k_mrr=10, k_ndcg=10, k_recall=100):
    """
    results: {query_id: [(passage_id, score), ...]} sorted by score descending
    qrels: {query_id: {passage_id: relevance_label}} where label >= 1 means relevant
    """
    mrr_scores = []
    ndcg_scores = []
    recall_scores = []
    
    for qid, ranked_list in results.items():
        relevant = set(pid for pid, rel in qrels.get(qid, {}).items() if rel >= 1)
        if not relevant:
            continue
        
        # MRR@10
        mrr = 0.0
        for rank, (pid, _) in enumerate(ranked_list[:k_mrr], start=1):
            if pid in relevant:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)
        
        # nDCG@10
        import math
        dcg = sum(1.0 / math.log2(rank + 1)
                  for rank, (pid, _) in enumerate(ranked_list[:k_ndcg], start=1)
                  if pid in relevant)
        ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k_ndcg) + 1))
        ndcg_scores.append(dcg / ideal_dcg if ideal_dcg > 0 else 0.0)
        
        # Recall@100
        retrieved = set(pid for pid, _ in ranked_list[:k_recall])
        recall_scores.append(len(relevant & retrieved) / len(relevant))
    
    return {
        "MRR@10":     sum(mrr_scores) / len(mrr_scores),
        "nDCG@10":    sum(ndcg_scores) / len(ndcg_scores),
        "Recall@100": sum(recall_scores) / len(recall_scores)
    }
```

### 11.4 Statistical significance testing

Apply **paired t-test** (scipy.stats.ttest_rel) to compare each pair of configurations on each metric and language.

```python
from scipy import stats

def test_significance(scores_a: list, scores_b: list, alpha=0.05):
    """
    scores_a, scores_b: per-query metric scores (same queries, same order)
    Returns: p-value, is_significant
    """
    t_stat, p_value = stats.ttest_rel(scores_a, scores_b)
    return p_value, p_value < alpha
```

If p < 0.05: report as statistically significant improvement.
If p >= 0.05: report as a tendency, not a confirmed finding.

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

Repeat for MRR@10 and Recall@100. The four pseudo-doc rows only apply once §15 is implemented; until then this table has the original five rows.

### 11.6 Delta computation for the research questions

**Sub-question 1 (technical):** the four-variant dev-set comparison (§8.3) identifies the best variant; delta = best variant metrics − Baseline 1 metrics (per language, per metric) on the test sets confirms the framework improves over no fine-tuning at all.

**Sub-question 2 (linguistic):** compare the (best variant − Baseline 1) delta across EN, DE, SK. If the SK delta is comparable to (not systematically smaller than) the EN/DE deltas, that indicates the enrichment benefit is not resource-level-dependent.

**Main RQ:** answered jointly by Sub-Q1 and Sub-Q2 — see "Research questions" in §1.

**Extension question (§15, planned):** delta = pseudo-doc-pipeline winner metrics − keyword-pipeline winner metrics (per language, per metric), computed once on the test sets alongside the Main RQ deltas above (§15.8).

---

## 12. Key Design Decisions

### Why keyword lists, not pseudo-documents?

SoftQE (Pimpalkhute et al., 2024) uses full pseudo-documents (up to 128 tokens, per Query2doc/Wang et al., 2023 §3.1, whose pre-generated pseudo-documents SoftQE reused directly) generated by `text-davinci-003`. This thesis uses compact keyword lists (5–10 terms, ~20–40 tokens) for three reasons:

1. Keywords keep the enriched input compact and predictable in length, regardless of the base model's sequence length limit (the current base model, gte-multilingual-base, supports up to 8192 tokens — this was a binding constraint under the earlier 128-token base model, where a raw query + separator + pseudo-document could exceed the limit and force truncation of the query itself).
2. Keyword lists are **less susceptible to hallucination** — a list of relevant terms is easier for an LLM to generate accurately than a coherent paragraph.
3. Keywords are **more language-neutral** — shorter, denser representations carry across languages more cleanly than full sentences with syntactic structure.

These three points were, until now, asserted rather than tested. §15 (planned) runs the pseudo-document pipeline this thesis originally chose not to pursue, so this design decision becomes an empirically answered comparison (the Extension question, §1) rather than a stated preference.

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

**Sub-question 1 answer:** Variant 4 > Baseline 1 across all three languages, statistically significant difference expected for EN and DE; may be smaller or borderline for SK due to machine-translated training data.

**Sub-question 2 answer:** (Variant 4 − Baseline 1) deltas for EN and DE expected to be larger than for SK, reflecting lower pre-training coverage and machine-translated training data for Slovak — i.e. only partial disparity mitigation would be the likely finding, not full parity.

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
| enriched query | Raw query concatenated with LLM-generated keywords; used as input to the teacher during Phase 1 and Phase 2 warm-up |
| privileged information | The keyword lists — information available only during training, not at inference time (LUPI framework) |
| FAISS | Facebook AI Similarity Search — library for fast approximate nearest-neighbour search over dense vectors |
| MRR@10 | Mean Reciprocal Rank at rank 10 — measures how early the first relevant passage appears |
| nDCG@10 | Normalised Discounted Cumulative Gain at rank 10 — measures ranking quality across the entire top 10 |
| Recall@100 | Fraction of all relevant passages appearing in the top 100 results |
| delta | The numeric difference between two metric values (e.g., Variant 4 nDCG@10 minus Baseline 1 nDCG@10) |
| ablation study | Systematic comparison of model variants, each with one component removed or changed, to isolate contributions |
| dev set | Development / validation set — used for hyperparameter tuning and variant selection during training |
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

**Status: planned, not yet implemented.** Scripts 17–23 below do not exist yet; this section is the design spec to implement against.

### 15.1 Motivation

SoftQE (Pimpalkhute et al., 2024) never compared keyword lists against its own pseudo-document expansion signal — it only ever used Q2D-style pseudo-documents (a full LLM-generated passage answering the query). This thesis's choice of keyword lists over pseudo-documents (§12) has so far been justified only by *a priori* reasoning (token footprint, hallucination risk, language-neutrality), never tested against the alternative. This extension runs the pseudo-document pipeline as a full parallel pipeline — mirroring the keyword pipeline variant-for-variant — so the comparison is symmetric and answers the Extension question in §1: does representation choice (keywords vs. pseudo-documents) affect retrieval quality, and does it interact with resource level across EN/DE/SK?

Everything **shared** with the keyword pipeline and reused as-is:
- The base encoder, `Alibaba-NLP/gte-multilingual-base` (unchanged architecture/hyperparameters — only the enrichment content differs)
- The dev/test split (script 13) — query-level and language-level, not expansion-type-specific
- Baseline 1 and its FAISS index (script 15) — off-the-shelf, no fine-tuning, expansion-type-agnostic
- The generation LLM, `utter-project/EuroLLM-9B-Instruct-2512` — the same model already validated for keyword quality (§5.5) is reused here rather than a different candidate, so that any quality difference observed between the two pipelines is attributable to expansion *type*, not to using a different generator

Everything the pseudo-doc pipeline needs **of its own**, and why: because the teacher is a single shared encoder used for both queries and passages (§1, "The core asymmetry"), fine-tuning it on pseudo-doc-enriched queries changes the same weights that encode passages. A pseudo-doc teacher's passage embeddings therefore differ from the keyword teacher's, even though the underlying passages are identical — so this pipeline needs its own teacher, its own cached embeddings, its own 4 student variants, and its own FAISS index. Only the generation LLM, the base architecture, and the evaluation data are shared.

### 15.2 Step 1 — Pseudo-Document Generation (script 17, analog of script 06)

For every training query in EN, DE, SK (the same queries already used for keyword generation), prompt EuroLLM-9B-Instruct-2512 to generate a pseudo-document that answers the query — reproducing Query2doc's own methodology (Wang et al., 2023, §2 "Method") directly, not a paraphrase of the summary given in SoftQE: the instruction is literally *"Write a passage that answers the given query"* (no genre specified — the few-shot examples alone carry the style), with **k=4** few-shot (query, positive_passage) pairs **randomly sampled** from the training data (seeded, for reproducibility — not hand-picked, and not simply the first N in file order), generated with **temperature=1 sampling** (also seeded) for **at most 128 tokens** — matching the paper's own reported settings exactly rather than an approximation of them. Unlike the original Q2D dataset (English-only, pre-generated by `text-davinci-003`, released as `intfloat/query2doc_msmarco`, which SoftQE reused directly rather than regenerating), this requires new generation for all three languages — there is no existing multilingual pseudo-doc dataset to reuse.

Output format, mirroring `keywords_{lang}_{model}.jsonl`:
```json
{"query_id": "123456", "query": "...", "language": "en", "pseudo_document": "..."}
```
Stored as `data/pseudodocs/pseudodocs_{lang}_eurollm-9b-instruct-2512.jsonl`.

**Quality check — lighter-weight than §5.5, deliberately:** the keyword pipeline ran a full 3-annotator human study (scripts 07/08) because it was choosing *which LLM* to use. Here the LLM choice is already fixed (reused from that study), so a full second annotation study isn't testing anything new. Instead: a **single annotator** manually inspects the **first 20** generated pseudo-documents in **each** of EN, DE, SK before scaling up to the full ~45,887-query generation run.

These are the *same* 20 underlying queries in all three languages, not 20 independently-chosen rows per language — the translation pipeline preserves row order, so the first 20 unique `query_id`s in `train_en.jsonl`, `train_de.jsonl`, and `train_sk_madlad_7b.jsonl` are identical (verified empirically, not assumed). This lets the single annotator compare the same 20 queries' pseudo-documents across languages directly, and script 18 checks the alignment defensively rather than assuming it silently.

Scored against `annotation/pseudodoc_quality/dimensions.txt` — the same 3 dimensions as the keyword rubric (`annotation/keyword_quality/dimensions.txt`: semantic relevance, expansion quality, linguistic appropriateness) plus a 4th, **factual accuracy**, since a free-form generated passage can hallucinate in a way a keyword list structurally cannot (e.g. the Cincinnati/Kentucky and Guillermo Guerrero/Joanne Germanotta hallucinations already observed in smoke-test output).

- **Script 18** (`18_prepare_pseudodocs_for_annotation.py`) writes the blank scoring template per language to `annotation/pseudodoc_quality/templates/`.
- **Script 19** (`19_pseudodoc_quality_analysis.py`, planned) reads the completed CSVs from `annotation/pseudodoc_quality/completed/` and reports descriptive statistics (mean/std/median per dimension) plus every flagged example (any dimension scored ≤ 2) as citable evidence — e.g. "X/20 inspected pseudo-documents were flagged for a factual-accuracy score ≤ 2" — rather than an unquantified "looked fine". Unlike script 08, there is no inter-annotator agreement or cross-model significance testing: one annotator, one model, nothing to compare against.

This is a deliberate scope reduction, not an oversight — flag it in the thesis write-up as an asymmetry between the two pipelines' quality-control rigor (3 annotators × 100 queries × model comparison, vs. 1 annotator × 20 queries × no comparison).

### 15.3 Step 2 — Enriched Input Construction (script 20, analog of script 09)

Identical to §6.1–6.3, substituting the pseudo-document for the keyword string:

```python
def build_enriched_query(query: str, pseudo_document: str) -> str:
    return f"{query} {SEP_TOKEN} {pseudo_document}"
```

Pseudo-documents are capped at 128 tokens at generation time (§15.2, matching Query2doc's own setting), longer than keywords but still well within `gte-multilingual-base`'s 8192-token limit — the sequence-length safety net (§6.2) is not a binding constraint here either, but worth re-confirming empirically (log what fraction of enriched queries approach the limit) rather than assuming it's negligible as in §6.2.

Output: `data/enriched_pseudodoc/train_enriched_{lang}.jsonl`, same schema as `data/enriched/train_enriched_{lang}.jsonl` (§6.3).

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

Per §11.1's rule that test sets are touched exactly once, **script 25 runs after both pipelines' dev-set ablations are complete** — this is why the keyword pipeline's own test-set evaluation was deferred rather than run immediately after script 16 (§1, sequencing note). Script 25 evaluates, once: Baseline 1, the keyword-pipeline winner, and the pseudo-doc-pipeline winner, on the test sets, computing MRR@10/nDCG@10/Recall@100 and paired significance tests (§11.4) for every pair.

**Extension delta:** delta = pseudo-doc-pipeline winner metrics − keyword-pipeline winner metrics (per language, per metric). Compare the size and direction of this delta between EN/DE and SK: if pseudo-docs underperform keywords disproportionately for SK, that's evidence the free-form generation in pseudo-documents hallucinates more in lower-resource Slovak — directly informing Sub-Q2 with a second, independent signal beyond the Main RQ's own (best variant − Baseline 1) comparison.

---
