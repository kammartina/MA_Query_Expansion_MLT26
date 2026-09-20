# TensorFlow Embedding Projector export

## What this is

A visual complement to `../translation_fidelity_check/`. That script gives a
precise number per query (cosine similarity to the EN version) and flags
outliers statistically. This one lets you *see* the eval queries laid out in
space, using [TensorFlow's Embedding Projector](https://projector.tensorflow.org)
— a free tool that takes a set of embeddings and shows them in an interactive
3D view you can rotate, zoom, filter and color by any metadata column.

## Why look at both

The similarity number tells you a query is an outlier. The spatial view tells
you *what it actually became*. Take query XY and its similarity score alone
just says "SK is far from EN". Looking at it in the projector shows the SK
point sitting inside the cluster of other Bratislava/Slovakia-topic queries —
i.e. you can see it wasn't garbled into noise, it was translated into a
*specific different question*. If several broken translations cluster
together rather than scattering randomly, that's a sign of a systematic
failure in the translation step, not isolated one-off errors — useful to know
before deciding how to handle it.

## What a good vs. bad translation looks like once loaded

- **Good:** for a given `query_id`, its EN, DE and SK points sit almost on top
  of each other — a tight triplet — because the encoder maps "same meaning,
  different language" to nearly the same location.
- **Bad:** the SK (or DE) point is stranded away from its own EN/DE siblings,
  sitting instead among queries that share its *actual* topic.

## Output files (once run)

- **`vectors.tsv`** — one row per query, its embedding as tab-separated
  numbers, no header. This is every EN/DE/SK query in dev and test, all in one
  shared space (same encoder as the rest of the pipeline:
  `Alibaba-NLP/gte-multilingual-base`).
- **`metadata.tsv`** — one row per query, same order as `vectors.tsv`, with
  columns `query_id`, `language`, `split`, `query` (the actual text, so you
  can read it when you click a point), and `sim_to_en` (blank for EN's own
  rows, since similarity-to-itself isn't meaningful to color by).

## How to run it

```
python visualization_eval_test_sets/projector_tensorflow/build_projector_files.py \
    2>&1 | tee logs/build_projector_files.log
```

Encodes ~7,000 short queries (dev + test × EN/DE/SK) — a couple of minutes,
same cost as the translation fidelity check.

## How to use the output

1. Go to [projector.tensorflow.org](https://projector.tensorflow.org).
2. Click **Load** in the left sidebar.
3. First file picker → `vectors.tsv`. Second file picker → `metadata.tsv`.
4. Click outside the panel — the projection appears.
5. Use the **Color by** dropdown (metadata columns) to color points by
   `language` first, to see the EN/DE/SK triplets; then try `sim_to_en` to
   make the low-similarity (likely mistranslated) points visually pop out.
6. Click any stranded point to see its `query_id` and text in the side panel,
   and cross-reference against `../translation_fidelity_check/translation_fidelity_flagged.csv`.

Everything runs client-side in your browser — nothing is uploaded to a
server, so there's no concern about sending eval data anywhere (not that it
matters much here, since mMARCO is a public dataset anyway).
