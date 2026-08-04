
"""
Split the existing dev set 50/50 into dev + test (§11.1).

MS MARCO/mMARCO's real test-set relevance judgments were never publicly
released -- only dev has public qrels. An earlier attempt to build a
genuinely independent test set from ~48,609 previously-unused official dev
queries was abandoned: their gold passages fall almost entirely outside the
ID range covered by the raw passage collections available locally
(data/raw/{en,de}/*_collection.tsv cover only ~6.5M and ~5.8M of the
official 8.84M passage IDs respectively). Checked directly across all
48,609 unused queries: zero were resolvable in both EN and DE from local
data. Fetching the missing passages was judged too large a scope increase,
so this simpler approach was used instead: split the existing 6,969-query
dev set in half.

The split happens ONCE on the shared query_id list (query_id is identical
across EN/DE/SK -- verified earlier: same queries, translated), then
applied identically to all three languages, so a given query lands in the
same half regardless of language -- keeping cross-lingual comparisons
aligned.

This OVERWRITES the existing dev_{lang}.jsonl files (shrinking them to
~3,485 rows each) and creates new test_{lang}.jsonl files (~3,484 rows
each). This is fully reproducible if ever needed: dev_{lang}.jsonl can
always be rebuilt from scratch via build_dev_jsonl() in
scripts/utils/data_utils.py (data/subsampled/qrels.dev.tsv + the existing
collections), none of which this script touches.

Input:
    data/processed/dev_en.jsonl
    data/processed/dev_de.jsonl
    data/processed/dev_sk_madlad_7b.jsonl

Output (all in data/processed/, overwriting/creating as noted above):
    dev_en.jsonl, dev_de.jsonl, dev_sk_madlad_7b.jsonl     -- shrunk to ~3,485 rows
    test_en.jsonl, test_de.jsonl, test_sk_madlad_7b.jsonl  -- new, ~3,484 rows

Usage:
    python scripts/13_split_dev_test.py
"""

import json
import os
import random

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")

DEV_FILES = {
    "en": "dev_en.jsonl",
    "de": "dev_de.jsonl",
    "sk": "dev_sk_madlad_7b.jsonl",
}
TEST_FILES = {
    "en": "test_en.jsonl",
    "de": "test_de.jsonl",
    "sk": "test_sk_madlad_7b.jsonl",
}
LANGUAGES = list(DEV_FILES)
SEED = 42


def load_dev_rows(lang: str) -> dict:
    """Return {query_id: row_dict} for a dev file."""
    path = os.path.join(PROCESSED_DIR, DEV_FILES[lang])
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            rows[row["query_id"]] = row
    return rows


def split_query_ids(query_ids: list) -> tuple:
    rng = random.Random(SEED)
    shuffled = query_ids[:]
    rng.shuffle(shuffled)
    midpoint = len(shuffled) // 2
    dev_ids = set(shuffled[:midpoint])
    test_ids = set(shuffled[midpoint:])
    return dev_ids, test_ids


def write_jsonl(rows: list, path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main():
    print("Loading existing dev sets ...")
    en_rows = load_dev_rows("en")
    query_ids = sorted(en_rows)  # sort first for a deterministic base order, independent of file line order
    print(f"  {len(query_ids):,} unique dev query_ids (from EN; identical across DE/SK)")

    dev_ids, test_ids = split_query_ids(query_ids)
    print(f"  Split (seed={SEED}): {len(dev_ids):,} dev / {len(test_ids):,} test")

    for lang in LANGUAGES:
        rows = load_dev_rows(lang)
        dev_rows = [rows[qid] for qid in query_ids if qid in dev_ids]
        test_rows = [rows[qid] for qid in query_ids if qid in test_ids]

        dev_path = os.path.join(PROCESSED_DIR, DEV_FILES[lang])
        test_path = os.path.join(PROCESSED_DIR, TEST_FILES[lang])

        write_jsonl(dev_rows, dev_path)
        write_jsonl(test_rows, test_path)
        print(f"  [{lang}] dev:  {len(dev_rows):,} rows -> {dev_path}")
        print(f"  [{lang}] test: {len(test_rows):,} rows -> {test_path}")

    print("\nDone.")


if __name__ == "__main__":
    main()
