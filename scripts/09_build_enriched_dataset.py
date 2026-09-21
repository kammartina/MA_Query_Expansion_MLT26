
"""
Build enriched training queries for Phase 1 teacher training.

Fuses each raw training query with its LLM-generated keywords (from the
quality-validated winning model, eurollm-9b-instruct-2512 — see
annotation/keyword_quality/results/keyword_quality_report.txt) using the
gte-multilingual-base tokenizer's separator token, </s>:

    enriched_query = f"{query} </s> {', '.join(keywords)}"

This enriched query is the query-side input for Phase 1 teacher training
only (PROJECT_PIPELINE.md §6-7). Dev/test data and Phase 2/inference stay
raw-query.

Also enforces the sequence-length safety net from PROJECT_PIPELINE.md §6.1:
if a fused input would exceed the model's 8192-token limit, keywords are
trimmed from the end (never the query) until it fits. Reports how many rows
needed trimming (expected ~0, given the 8192-token limit).

Input:
    data/processed/train_en.jsonl
    data/processed/train_de.jsonl
    data/processed/train_sk_madlad_7b.jsonl
    data/keywords/keywords_{en,de,sk}_{model}.jsonl

Output:
    data/enriched/train_enriched_{en,de,sk}.jsonl if --model is the default
    (eurollm-9b-instruct-2512), matching the existing files; otherwise the part
    of --model beyond the default is appended as a suffix, e.g. --model
    eurollm-9b-instruct-2512_promptv3 writes train_enriched_{en,de,sk}_promptv3.jsonl
    -- so the output filename always tracks which keywords file was read, with
    no separate flag to keep in sync.
    Each line: {query_id, enriched_query, language, positive_passage,
                negative_passages}
    (the plain "query" is intentionally omitted — the student trains on
    data/processed/train_{lang}.jsonl directly, joinable by query_id)

Usage:
    python scripts/09_build_enriched_dataset.py
    python scripts/09_build_enriched_dataset.py --lang en
    python scripts/09_build_enriched_dataset.py --model eurollm-9b-instruct-2512_promptv3

    All implemented arguments:
        --lang   en|de|sk   default: all three
        --model  MODEL      keyword-generation model to use, default: eurollm-9b-instruct-2512
"""

import argparse
import json
import os

from tqdm import tqdm
from transformers import AutoTokenizer

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(ROOT, "data", "processed")
KW_DIR       = os.path.join(ROOT, "data", "keywords")
ENRICHED_DIR = os.path.join(ROOT, "data", "enriched")

BASE_MODEL    = "Alibaba-NLP/gte-multilingual-base"
SEP_TOKEN     = "</s>"
MAX_LENGTH    = 8192
DEFAULT_MODEL = "eurollm-9b-instruct-2512"

TRAIN_FILES = {
    "en": "train_en.jsonl",
    "de": "train_de.jsonl",
    "sk": "train_sk_madlad_7b.jsonl",
}

LANGUAGES = list(TRAIN_FILES)


def load_keywords(lang: str, model: str) -> dict[str, list[str]]:
    path = os.path.join(KW_DIR, f"keywords_{lang}_{model}.jsonl")
    keywords: dict[str, list[str]] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            keywords[row["query_id"]] = row["keywords"]
    return keywords


def build_enriched_query(query: str, keywords: list[str], tokenizer) -> tuple[str, bool]:
    """Join query + SEP + keywords; trim keywords (never the query) if over MAX_LENGTH.

    Returns (enriched_query, was_trimmed).
    """
    kw_list = list(keywords)
    enriched = f"{query} {SEP_TOKEN} {', '.join(kw_list)}"
    n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
    if n_tokens <= MAX_LENGTH:
        return enriched, False

    while len(kw_list) > 1:
        kw_list.pop()
        enriched = f"{query} {SEP_TOKEN} {', '.join(kw_list)}"
        n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
        if n_tokens <= MAX_LENGTH:
            break
    return enriched, True


def get_output_suffix(model: str) -> str:
    """'' for the default model (unsuffixed output, matches the existing v1 files);
    otherwise whatever follows DEFAULT_MODEL in the --model string, e.g.
    'eurollm-9b-instruct-2512_promptv3' -> '_promptv3'."""
    if model == DEFAULT_MODEL:
        return ""
    return "_" + model[len(DEFAULT_MODEL):].lstrip("_") if model.startswith(DEFAULT_MODEL) else f"_{model}"


def process_language(lang: str, model: str, tokenizer) -> None:
    train_path = os.path.join(DATA_DIR, TRAIN_FILES[lang])
    out_path   = os.path.join(ENRICHED_DIR, f"train_enriched_{lang}{get_output_suffix(model)}.jsonl")
    os.makedirs(ENRICHED_DIR, exist_ok=True)

    keywords = load_keywords(lang, model)
    print(f"\n  [{lang.upper()}] {len(keywords):,} queries with keywords ({model})")

    n_written, n_missing, n_trimmed = 0, 0, 0
    with open(train_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"  Enriching {lang}", unit="rows"):
            row = json.loads(line)
            kw = keywords.get(row["query_id"])
            if kw is None:
                n_missing += 1
                continue
            enriched, trimmed = build_enriched_query(row["query"], kw, tokenizer)
            if trimmed:
                n_trimmed += 1
            fout.write(json.dumps({
                "query_id":          row["query_id"],
                "enriched_query":    enriched,
                "language":          lang,
                "positive_passage":  row["positive_passage"],
                "negative_passages": row["negative_passages"],
            }, ensure_ascii=False) + "\n")
            n_written += 1

    print(f"  Wrote {n_written:,} rows -> {out_path}")
    if n_missing:
        print(f"  Skipped {n_missing:,} rows with no matching keywords entry.")
    print(f"  Trimmed keywords for {n_trimmed:,} rows ({n_trimmed / max(n_written, 1):.2%}).")


def main():
    parser = argparse.ArgumentParser(description="Build enriched training queries for Phase 1 teacher training.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None,
                         help="Only process this language (default: all three).")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                         help=f"Keyword-generation model to use (default: {DEFAULT_MODEL}).")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES

    print(f"Loading tokenizer: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    for lang in langs:
        process_language(lang, args.model, tokenizer)


if __name__ == "__main__":
    main()
