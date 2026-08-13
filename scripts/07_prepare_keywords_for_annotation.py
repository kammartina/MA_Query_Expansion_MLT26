"""
Prepare annotation templates for keyword quality evaluation.

Converts each keyword JSONL file into a CSV ready for human annotation.
Produces one CSV per language × model combination found in data/keywords/.

Models are discovered per language from the files present
(data/keywords/keywords_{lang}_{model}.jsonl) rather than hardcoded, since the
candidate models differ across languages (e.g. Slovak has an extra
SK-tuned variant).

For each language, selects the first 100 query_ids that have non-empty
keywords in ALL models for that language, so annotators compare the same
queries across models.

Input:
    data/keywords/keywords_{lang}_{model}.jsonl   (one per language x model found)

Each CSV contains up to 100 rows (fewer if fewer than 100 query_ids have
valid keywords in every model for that language -- a [WARN] is printed in
that case) with empty score columns for annotators to fill:
    semantic_relevance, expansion_quality, linguistic_appropriateness

Output files (annotation/keyword_quality/templates/):
    {lang}_{model}_keywords.csv   # one per language × model found

Usage:
    python scripts/07_prepare_keywords_for_annotation.py
    (no CLI arguments implemented)
"""

import csv
import glob
import json
import os
import re

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "keywords")
OUT_DIR  = os.path.join(ROOT, "annotation", "keyword_quality", "templates")

LANGUAGES = ["en", "de", "sk"]
N         = 100

SCORE_COLS = ["semantic_relevance", "expansion_quality", "linguistic_appropriateness"]


def discover_models(lang: str) -> list[str]:
    """Find all model names with a keywords file for this language, sorted."""
    pattern = os.path.join(DATA_DIR, f"keywords_{lang}_*.jsonl")
    models = []
    for path in sorted(glob.glob(pattern)):
        fname = os.path.basename(path)
        m = re.match(rf"^keywords_{re.escape(lang)}_(.+)\.jsonl$", fname)
        if m:
            models.append(m.group(1))
    return models


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def select_shared_rows(data: dict[str, list[dict]], models: list[str], n: int) -> list[str]:
    """Return the first n query_ids with non-empty keywords in ALL models.

    Preserves the order from the first model's rows.
    """
    valid_by_model = {
        model: {row["query_id"] for row in data[model] if row.get("keywords")}
        for model in models
    }
    shared = []
    for row in data[models[0]]:
        qid = row["query_id"]
        if row.get("keywords") and all(qid in valid_by_model[m] for m in models):
            shared.append(qid)
        if len(shared) == n:
            break
    return shared


def write_template(out_path: str, rows: list[dict]) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["order", "query_id", "query", "keywords"] + SCORE_COLS)
        for i, row in enumerate(rows, start=1):
            keywords_str = ", ".join(row["keywords"]) if isinstance(row["keywords"], list) else row["keywords"]
            writer.writerow([i, row["query_id"], row["query"], keywords_str] + [""] * len(SCORE_COLS))
    print(f"  Wrote {len(rows)} rows → {os.path.relpath(out_path, ROOT)}")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    for lang in LANGUAGES:
        models = discover_models(lang)
        if len(models) < 2:
            print(f"  [WARN] {lang}: found {len(models)} model(s), need at least 2 to compare. Skipping.")
            continue
        print(f"\n[{lang.upper()}] models found: {', '.join(models)}")

        data = {
            model: load_jsonl(os.path.join(DATA_DIR, f"keywords_{lang}_{model}.jsonl"))
            for model in models
        }

        shared_ids = select_shared_rows(data, models, N)
        if len(shared_ids) < N:
            print(f"  [WARN] {lang}: only {len(shared_ids)} shared queries with valid keywords (expected {N})")

        for model in models:
            by_id = {row["query_id"]: row for row in data[model]}
            rows = [by_id[qid] for qid in shared_ids if qid in by_id]
            out_path = os.path.join(OUT_DIR, f"{lang}_{model}_keywords.csv")
            write_template(out_path, rows)

    print("\nDone.")


if __name__ == "__main__":
    main()
