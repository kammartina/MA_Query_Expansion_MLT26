# Translation fidelity check — results

Run of `check_translation_fidelity.py` on all of dev + test, EN vs DE/SK
(`Alibaba-NLP/gte-multilingual-base`, cosine similarity, Tukey IQR fence per
split × language group).

## Table

| split | language | n | mean similarity | flagged | flagged % |
|---|---|---:|---:|---:|---:|
| dev  | DE | 3,484 | 0.844 | 93 | 2.67% |
| dev  | SK | 3,484 | 0.817 | 34 | 0.98% |
| test | DE | 3,485 | 0.847 | 83 | 2.38% |
| test | SK | 3,485 | 0.815 | 30 | 0.86% |

Min/max per group (from the run log): DE dev 0.463–1.000, SK dev 0.404–1.000,
DE test 0.457–1.000, SK test 0.396–1.000.

**Totals: 240 flagged out of 13,938 dev+test query-pairs checked (6,969
queries × 2 languages) — 1.72% overall.**

## Sum-up

- **DE has more flagged outliers than SK** (176 vs 64) — this cuts against
  what the earlier hand-sample suggested (all 4 manually-found mistranslations
  were SK). DE's translation step isn't clean either; it just hadn't been
  checked at scale before now.
- **SK sits systematically lower even among "normal" queries** (median ~0.82
  vs DE's ~0.85) — SK is a harder language for this encoder to align with EN
  in general, separate from the outlier count. That's a difference in overall
  difficulty, not necessarily in how often translation broke outright.
- **dev and test look consistent with each other** within each language (DE:
  2.67% vs 2.38%; SK: 0.98% vs 0.86%) — the corruption isn't concentrated in
  one split, so whatever's causing it affects both roughly equally.

## Next step

Hand-check `translation_fidelity_flagged.csv` (sorted worst-first) to confirm
the flagged rows are genuine topic-mismatches and not just legitimately
distant phrasing, then decide: filter them out of dev/test, keep them with a
noted caveat, or re-translate just those query_ids — before the one-time
`scripts/25_evaluate_test.py` run.
