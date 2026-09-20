# Semantic retrieval simulation

Screens prompt versions v1/v2/v3 (`scripts/06_generate_keywords.py`) by
measuring what actually matters — does enrichment help find the right
passage — rather than inferring it from lexical statistics
(`../analyze_keywords_statistically/`, which turned out not to differentiate
the versions at all).

## Method

For the 100 smoke-test queries per language, builds the enriched query
exactly as `scripts/09_build_enriched_dataset.py` does (`query </s>
keyword, keyword, ...`), encodes it, and searches a real passage index —
once plain (no keywords), once per prompt version. Scored with the same
pytrec_eval-based MRR@10/nDCG@10 as `scripts/16_evaluate_dev.py`.

**This went through three versions before the comparison was valid — worth
knowing, because it changes how much to trust each number:**

1. *Small synthetic pool* (~900 passages built from the 100 queries' own
   triples). The plain query alone already scored ~0.97-0.995 — a ceiling
   with no room for any prompt to show a difference. Discarded.
2. *Full 201,642-passage index* (`indexes/faiss_baseline1_{lang}.index`,
   script 15), but with the **off-the-shelf** encoder. Every enriched
   version scored *worse* than plain, uniformly, in every language — but
   that encoder was never trained to read the `query </s> keywords` format
   at all (per `PROJECT_PIPELINE.md`, only the teacher is), so this was
   measuring "how much does extra text dilute an untrained embedding," not
   keyword quality. Discarded.
3. **Full index + the trained teacher encoder** (`models/teacher`, the only
   component in the pipeline actually trained on enriched queries, searched
   against `indexes/faiss_{lang}.index` — the matching teacher-encoded
   passage index from script 14). This is the version whose results are
   below.

Copied rather than imported from `scripts/` (see the file's own docstring
for exact line references): `SEP_TOKEN` and the enrichment format from
script 09, the encoder settings and `compute_metrics()` from script 16.

## Running it

```
CUDA_VISIBLE_DEVICES=<n> python prompt_eda/analyze_keywords_semantically/simulate_retrieval.py \
    --batch-size 256 2>&1 | tee logs/simulate_retrieval.log
```

## Output

- **`simulated_retrieval.png`** — MRR@10 and nDCG@10 per language, grouped
  by config (plain/v1/v2/v3).
- **`simulated_retrieval.csv`** — the same numbers, long format.

## Result

nDCG@10 / MRR@10, teacher encoder, full teacher-encoded index:

| language | plain | v1 | v2 | v3 |
|---|---|---|---|---|
| EN nDCG@10 | 0.836 | 0.854 | 0.852 | **0.859** |
| EN MRR@10 | 0.792 | 0.809 | 0.810 | **0.819** |
| DE nDCG@10 | 0.743 | 0.774 | 0.764 | **0.779** |
| DE MRR@10 | 0.697 | 0.714 | 0.708 | **0.723** |
| SK nDCG@10 | **0.636** | 0.627 | 0.630 | 0.621 |
| SK MRR@10 | **0.592** | 0.577 | 0.579 | 0.569 |

**EN and DE: all three prompts beat the plain query, and v3 wins both by
the widest margin.** Notably, `models/teacher` was trained only on v1-style
keywords — if the result were purely teacher bias, v1 would be expected to
win by default. It doesn't; v3 does, on both languages where enrichment
helps at all.

**SK flips: plain (with no keywords at all) beats all three enriched versions, and v3 is the worst of
the three** (though the gap to plain is small, ~1.5 points nDCG). Not fully
explained — a real cross-lingual effect, or a symptom of the translation
corruption found separately in
`../../visualization_eval_test_sets/translation_fidelity_check/` (the same
`madlad-7b` step also produced the SK *training* queries this simulation
uses, not just the dev/test queries that check was scoped to).

**On leakage:** v1 is the leakiest prompt of the three and doesn't win in
any language — beaten by v3 in EN/DE, roughly tied with v2 in SK. If this
metric purely rewarded leaked answers, v1 should dominate; it doesn't. Mild
evidence that v3's edge in EN/DE isn't just riding on answer-leakage, but
this metric structurally can't separate "genuine vocabulary bridging" from
"leaked knowledge helping" on its own — see the stratified-evaluation
discussion in the top-level thesis notes for the question this doesn't
answer.

## What this is not

A screening tool for choosing a prompt before committing to the full,
expensive pipeline run — not a substitute for it. It's a 100-query sample,
not the full 45,887-query corpus; it uses a teacher trained on v1's
keywords, not one retrained on each candidate version; and it measures
retrieval helpfulness, which structurally can't distinguish genuine
vocabulary-bridging from riding on leaked answers. The actual dev-set
verdict only comes from running `scripts/16_evaluate_dev.py` after the full
pipeline (`06 -> 09 -> 10 -> 11 -> 12 -> 14`) has been re-run with the
chosen prompt version.
