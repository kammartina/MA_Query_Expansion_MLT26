"""
Prepare annotation templates for keyword quality evaluation.

Converts each keyword JSONL file into a CSV ready for human annotation.
Produces one CSV per language × model combination (6 files total).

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
    python scripts/05_prepare_keywords_for_annotation.py
"""

import csv
import json
import os

ROOT     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(ROOT, "data", "keywords")
OUT_DIR  = os.path.join(ROOT, "annotation", "keyword_quality", "templates")

FILES = [
    ("en", "mistral",  "keywords_en_mistral.jsonl"),
    ("en", "eurollm",  "keywords_en_eurollm.jsonl"),
    ("de", "mistral",  "keywords_de_mistral.jsonl"),
    ("de", "eurollm",  "keywords_de_eurollm.jsonl"),
    ("sk", "mistral",  "keywords_sk_mistral.jsonl"),
    ("sk", "eurollm",  "keywords_sk_eurollm.jsonl"),
]

SCORE_COLS = ["semantic_relevance", "specificity", "linguistic_appropriateness", "coverage"]


def load_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            rows.append(json.loads(line))
    return rows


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

    for lang, model, filename in FILES:
        rows = load_jsonl(os.path.join(DATA_DIR, filename))[:50]
        out_path = os.path.join(OUT_DIR, f"{lang}_{model}_keywords.csv")
        write_template(out_path, rows)

    print("\nDone.")


if __name__ == "__main__":
    main()
