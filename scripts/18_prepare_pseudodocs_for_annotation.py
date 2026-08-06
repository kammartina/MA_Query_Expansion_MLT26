
"""
Prepare annotation templates for pseudo-document quality review (PROJECT_PIPELINE.md §15.2).

Analog of scripts/07_prepare_keywords_for_annotation.py, simplified for a
single annotator (you) reviewing a single, already-fixed generation model
(EuroLLM-9B-Instruct-2512, per script 17 -- not a comparison, so unlike
script 07 there is no cross-model blinding needed).

Takes the FIRST N generated pseudo-documents per language (matching the
translation-quality and keyword-quality annotation convention -- first N,
not a random sample). Because query_id order is identical across EN/DE/SK
(the translation pipeline preserves row order -- verified: the first 20
unique query_ids in train_en.jsonl, train_de.jsonl, and
train_sk_madlad_7b.jsonl are the same list, same order), the first N rows
in each language's pseudodocs file are the same N underlying queries,
just in each language. This is checked defensively below rather than
assumed silently.

Converts the sample into a CSV ready for self-annotation against
annotation/pseudodoc_quality/dimensions.txt (1-5 Likert), which extends the
keyword rubric (annotation/keyword_quality/dimensions.txt) with a 4th
dimension -- Factual Accuracy -- since a free-form generated passage can
hallucinate in a way a keyword list structurally cannot.

Each CSV contains N rows with empty score columns for you to fill in:
    semantic_relevance, expansion_quality, linguistic_appropriateness, factual_accuracy
plus a free-text "notes" column, for flagging specific issues.

Input:
    data/pseudodocs/pseudodocs_{lang}_eurollm-9b-instruct-2512.jsonl   (script 17)

Output (annotation/pseudodoc_quality/templates/):
    {lang}_pseudodocs.csv

Usage:
    python scripts/18_prepare_pseudodocs_for_annotation.py
    python scripts/18_prepare_pseudodocs_for_annotation.py --lang en --n 20
"""

import argparse
import csv
import json
import os

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR  = os.path.join(ROOT, "data", "pseudodocs")
OUT_DIR   = os.path.join(ROOT, "annotation", "pseudodoc_quality", "templates")

LANGUAGES = ["en", "de", "sk"]
MODEL_KEY = "eurollm-9b-instruct-2512"  # fixed, see script 17 -- not a comparison
N         = 20

SCORE_COLS = [
    "semantic_relevance",
    "expansion_quality",
    "linguistic_appropriateness",
    "factual_accuracy",
]


def get_input_path(lang: str) -> str:
    return os.path.join(DATA_DIR, f"pseudodocs_{lang}_{MODEL_KEY}.jsonl")


def load_first_n(path: str, n: int) -> list[dict]:
    """Return the first n rows in file order (query_id order matches across
    EN/DE/SK -- see module docstring)."""
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= n:
                break
    return rows


def write_template(out_path: str, rows: list[dict]) -> None:
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["order", "query_id", "query", "pseudo_document"] + SCORE_COLS + ["notes"])
        for i, row in enumerate(rows, start=1):
            writer.writerow(
                [i, row["query_id"], row["query"], row["pseudo_document"]]
                + [""] * len(SCORE_COLS) + [""]
            )
    print(f"  Wrote {len(rows)} rows -> {os.path.relpath(out_path, ROOT)}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare annotation templates for pseudo-document quality review.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None, help="Only prepare this language (default: all three).")
    parser.add_argument("--n", type=int, default=N, help=f"Number of examples to take per language (default: {N}).")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES
    os.makedirs(OUT_DIR, exist_ok=True)

    selected_qids: dict[str, list[str]] = {}
    for lang in langs:
        input_path = get_input_path(lang)
        if not os.path.exists(input_path):
            print(f"  [WARN] {lang}: {input_path} not found -- run script 17 for this language first. Skipping.")
            continue

        rows = load_first_n(input_path, args.n)
        if len(rows) < args.n:
            print(f"  [WARN] {lang}: only {len(rows)} pseudo-documents available (requested {args.n}).")
        selected_qids[lang] = [row["query_id"] for row in rows]
        print(f"\n[{lang.upper()}] Taking first {len(rows)} rows.")

        out_path = os.path.join(OUT_DIR, f"{lang}_pseudodocs.csv")
        write_template(out_path, rows)

    # Defensive check: the whole point of "first N" is that it's the SAME N
    # queries across languages (see module docstring) -- verify rather than
    # silently assume, in case an upstream change ever breaks the ordering.
    if len(selected_qids) > 1:
        reference_lang, reference_qids = next(iter(selected_qids.items()))
        for lang, qids in selected_qids.items():
            if qids != reference_qids:
                print(
                    f"\n  [WARN] {lang}'s first {len(qids)} query_ids differ from "
                    f"{reference_lang}'s -- the annotated queries will NOT be aligned "
                    f"across languages. Check upstream data ordering."
                )
                break
        else:
            print(f"\n  Confirmed: same {len(reference_qids)} query_ids selected across all prepared languages.")

    print("\nDone. Fill in the score columns (1-5, see annotation/pseudodoc_quality/dimensions.txt),")
    print("save to annotation/pseudodoc_quality/completed/{lang}_pseudodocs.csv, then run script 19 to analyze.")


if __name__ == "__main__":
    main()
