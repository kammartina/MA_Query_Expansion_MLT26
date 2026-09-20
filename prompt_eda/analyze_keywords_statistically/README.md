# Statistical keyword-quality analysis

First attempt at screening prompt versions v1/v2/v3 (`scripts/06_generate_keywords.py`)
without human judgement, using lexical statistics. Superseded in practice by
`../analyze_keywords_semantically/` — see "What this analysis couldn't answer"
below — but kept because it's a real, if negative, result worth documenting.

## Method

Two measures, on the 100-query smoke-test window per language, for each prompt
version:

- **Specificity** — mean IDF (inverse document frequency) of a keyword's
  tokens, from `sklearn.feature_extraction.text.TfidfVectorizer` fitted on
  that language's full passage collection (`train_{lang}.jsonl`, positives +
  negatives, deduplicated). A keyword like `"geography"` that occurs in most
  passages narrows a search very little (low IDF); one like `"vexillology"`
  that occurs in few passages narrows it a lot (high IDF).
- **OOV rate** — share of keyword tokens that don't appear in the passage
  collection at all. These can never lexically match anything, so they're
  dead weight regardless of how specific they look; misspellings and
  invented terms land here.

The two are reported separately, deliberately: folding an unseen token into
the IDF calculation would score it as *maximally specific* (since it appears
in zero passages), which would reward exactly the misspellings this was
meant to catch.

## Running it

```
python prompt_eda/analyze_keywords_statistically/analyze_keyword_specificity.py \
    2>&1 | tee logs/keyword_specificity.log
```

## Output

- **`keyword_specificity.png`** — left: box plot of specificity per language
  per prompt version. Right: bar chart of OOV rate per language per version.
- **`keyword_specificity.csv`** — every keyword scored individually (tokens,
  OOV count, mean IDF), long format.

## Result

| language | version | keywords | mean IDF | OOV % |
|---|---|---:|---:|---:|
| EN | v1 | 967 | 7.55 | 2.79 |
| EN | v2 | 923 | 7.41 | 0.69 |
| EN | v3 | 716 | 7.49 | 0.53 |
| DE | v1 | 880 | 8.84 | 24.67 |
| DE | v2 | 918 | 8.98 | 19.69 |
| DE | v3 | 743 | 8.60 | 13.24 |
| SK | v1 | 886 | 8.44 | 9.68 |
| SK | v2 | 883 | 8.38 | 4.03 |
| SK | v3 | 703 | 8.24 | 4.09 |

**The specificity measure is essentially a null result — the box plots sit
almost exactly on top of each other.** An initial read of a handful of
examples suggested v3's keywords looked "vaguer" (e.g. `geography,
commodities`), but at scale that impression doesn't hold: median IDF across
~750-950 keywords per group barely moves between versions. What *does*
change is quantity, not specificity — v3 produces fewer keywords per query
(the "up to 8" cap replacing v1/v2's 5-10 floor), not less specific ones.

**The OOV comparison is confounded and shouldn't be read as "v3 is
cleanest":**
- v1's file predates two code fixes made during this analysis
  (`no_repeat_ngram_size` corrupting spelling, and a quote-parsing bug in
  `parse_keywords()`), so its higher OOV rate partly measures those bugs,
  not the prompt.
- DE's high OOV rate across all three versions is mostly German compound
  morphology (`nagelveränderungen`, `bundesfinanzministerium`) — real,
  correctly-spelled German words that just don't appear as exact strings in
  the passage collection. It says more about German than about keyword
  quality.

## What this analysis couldn't answer

Both measures are lexical — they ask "would this word match by exact string
overlap," which is what a BM25-style retriever cares about. The pipeline's
actual retriever is a dense bi-encoder, which never computes IDF or checks
vocabulary membership at all; it compares meaning in embedding space. A
keyword can score low here (high OOV, low IDF) and still be exactly what the
encoder needs, or score well here and be semantically useless.

This is why the follow-up analysis in `../analyze_keywords_semantically/`
switched to measuring retrieval directly — ranking real passages with the
pipeline's own encoder — rather than trying to infer quality from lexical
statistics about a model that doesn't use them.
