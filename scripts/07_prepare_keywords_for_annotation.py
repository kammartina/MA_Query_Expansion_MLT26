"""
Prepare annotation templates for keyword quality evaluation.

Converts each keyword JSONL file into a CSV ready for human annotation.
Produces one CSV per language × model combination (6 files total).

For each language, selects the first 50 query_ids that have non-empty keywords
in BOTH models, so annotators compare the same queries across models.

Each CSV contains 50 rows with empty score columns for annotators to fill:
    semantic_relevance, specificity, linguistic_appropriateness, coverage

Output files (annotation/keyword_quality/templates/):
    en_mistral_keywords.csv
    en_eurollm_keywords.csv
    de_mistral_keywords.csv
    de_eurollm_keywords.csv
    sk_mistral_keywords.csv
    sk_eurollm_keywords.csv

Usage:
    python scripts/07_prepare_keywords_for_annotation.py
"""

import csv
import json
import os

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "keywords")
OUT_DIR  = os.path.join(ROOT, "annotation", "keyword_quality", "templates")

LANGUAGES = ["en", "de", "sk"]
MODELS    = ["mistral-7b", "eurollm-9b"]
N         = 50

SCORE_COLS = ["semantic_relevance", "specificity", "linguistic_appropriateness", "coverage"]


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


def select_shared_rows(rows_a: list[dict], rows_b: list[dict], n: int) -> list[str]:
    """Return the first n query_ids with non-empty keywords in both model files.

    Preserves the order from rows_a.
    """
    valid_b = {
        row["query_id"]
        for row in rows_b
        if row.get("keywords")
    }
    shared = []
    for row in rows_a:
        if row.get("keywords") and row["query_id"] in valid_b:
            shared.append(row["query_id"])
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
        data = {}
        for model in MODELS:
            path = os.path.join(DATA_DIR, f"keywords_{lang}_{model}.jsonl")
            data[model] = load_jsonl(path)

        shared_ids = select_shared_rows(data[MODELS[0]], data[MODELS[1]], N)
        if len(shared_ids) < N:
            print(f"  [WARN] {lang}: only {len(shared_ids)} shared queries with valid keywords (expected {N})")

        shared_set = set(shared_ids)
        for model in MODELS:
            by_id = {row["query_id"]: row for row in data[model]}
            rows = [by_id[qid] for qid in shared_ids if qid in by_id]
            out_path = os.path.join(OUT_DIR, f"{lang}_{model}_keywords.csv")
            write_template(out_path, rows)

    print("\nDone.")


if __name__ == "__main__":
    main()
