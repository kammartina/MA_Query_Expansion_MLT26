# Translation fidelity check

Checks whether the evaluation sets (`dev_{lang}.jsonl`, `test_{lang}.jsonl`) are
actually clean, separately from the answer-leakage question that motivated the
prompt-version work in `scripts/06_generate_keywords.py`.

## Why this exists

While sampling 20 example queries across EN/DE/SK for the keyword-prompt work,
4 of them turned out to have Slovak text that wasn't a translation of the
English query at all — a different question entirely, e.g.:

| query_id | EN | SK |
|---|---|---|
| 394200 | "in what part of kentucky is cincinnati located" | "in what part of Slovakia is **Bratislava** located" |
| 604644 | "what county is cooper city in in florida" | "how much does a **hotel** cost in Cooper City" |

Since `dev_sk_madlad_7b.jsonl` / `test_sk_madlad_7b.jsonl` come from the same
`madlad-7b` translation step (`scripts/03_translate_slovak.py`) as the queries
sampled by hand, this is very likely not limited to those 4. **This matters because 
these are the actual files the reported nDCG@10/MRR@10 numbers are computed 
on** (`scripts/16_evaluate_dev.py`, `scripts/25_evaluate_test.py`) — unlike 
the keyword-leakage issue, which only ever touches training data (`data/keywords/`,
`data/enriched/`), never dev/test.

## Method

For every query in dev and test, encode the EN text and the DE/SK text with
the same off-the-shelf encoder the pipeline evaluates with
(`Alibaba-NLP/gte-multilingual-base`), and compute the cosine similarity
between the EN embedding and the DE/SK embedding of the *same* `query_id`.

A faithful translation keeps the same meaning, so it lands close to its EN
counterpart in embedding space. A mistranslation into a different topic — like
Bratislava standing in for Cincinnati — does not, and shows up as a
low-similarity outlier.

Outliers are flagged with **Tukey's IQR fence** (`similarity < Q1 - 1.5×IQR`,
computed per split × language group) — the standard boxplot outlier rule, not
a similarity cutoff picked by eye.

This only checks the raw query text. It has nothing to do with model quality,
training data, or the keyword-prompt work — it's a check on whether the
evaluation data itself is trustworthy, run once before any of that.

## Running it

```
python visualization_eval_test_sets/translation_fidelity_check/check_translation_fidelity.py \
    2>&1 | tee logs/translation_fidelity_check.log
```

Takes a couple of minutes — it's just encoding ~7,000 short queries (dev + test
× EN/DE/SK), no training involved.

## Output

- **`translation_fidelity.png`** — left panel: distribution of similarity
  scores per split/language (a box plot, so the flagged outliers are the
  points below the lower whisker). Right panel: what percentage of queries got
  flagged, per split/language.
- **`translation_fidelity.csv`** — every query checked: both language versions
  of the text side by side, the similarity score, and the outlier flag.
- **`translation_fidelity_flagged.csv`** — just the flagged rows, sorted by
  similarity (worst first). This is the list to hand-check.

## What to do with the result

1. Open `translation_fidelity_flagged.csv` and read through the flagged rows —
   confirm they're genuinely mistranslations (different topic) and not just
   legitimately different phrasing that happens to embed a bit further away.
2. Decide what to do with the confirmed ones: filter them out of dev/test,
   keep them but note the caveat in the write-up, or re-translate just those
   query_ids.
3. If SK ends up scoring meaningfully worse than EN/DE in the real evaluation,
   this tells you whether that's a genuine finding about the technique working
   less well on a lower-resource language (Sub-question 2), or partly an
   artifact of broken translations sitting in the eval set.
