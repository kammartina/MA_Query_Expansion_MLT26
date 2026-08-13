
"""
Build enriched training queries for the pseudo-doc pipeline's Phase 1 teacher
training (PROJECT_PIPELINE.md §15.3, analog of script 09).

Fuses each raw training query with its LLM-generated pseudo-document (from
EuroLLM-9B-Instruct-2512, reused from the keyword pipeline -- see script 17's
docstring for why) using the gte-multilingual-base tokenizer's separator
token, </s>:

    enriched_query = f"{query} </s> {pseudo_document}"

This enriched query is the query-side input for the pseudo-doc pipeline's
Phase 1 teacher training only (§15.4). Dev/test data and Phase 2/inference
stay raw-query, exactly as in the keyword pipeline (§6-7).

Also enforces the §6.1/§15.3 sequence-length safety net, even though non-binding because gte-multilingual-base
supports 8192 tokens. Kept as defensive code -- if ever triggered, trims the
pseudo-document word-by-word from the end (never the query), since unlike
script 09's keyword list, a pseudo-document has no natural list structure to
trim item-by-item.

Input:
    data/processed/train_en.jsonl
    data/processed/train_de.jsonl
    data/processed/train_sk_madlad_7b.jsonl
    data/pseudodocs/pseudodocs_{en,de,sk}_eurollm-9b-instruct-2512.jsonl

Output:
    data/enriched_pseudodoc/train_enriched_{en,de,sk}.jsonl
    Each line: {query_id, enriched_query, language, positive_passage,
                negative_passages}
    (the plain "query" is intentionally omitted -- the student trains on
    data/processed/train_{lang}.jsonl directly, joinable by query_id,
    exactly as in the keyword pipeline's §6.2)

Usage:
    python scripts/20_build_enriched_pseudodoc_dataset.py
    python scripts/20_build_enriched_pseudodoc_dataset.py --lang en

    All implemented arguments:
        --lang   en|de|sk   default: all three
        --model  MODEL      pseudo-document generation model to use, default: eurollm-9b-instruct-2512
"""

import argparse
import json
import os

from tqdm import tqdm
from transformers import AutoTokenizer

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR     = os.path.join(ROOT, "data", "processed")
PSEUDODOC_DIR = os.path.join(ROOT, "data", "pseudodocs")
ENRICHED_DIR = os.path.join(ROOT, "data", "enriched_pseudodoc")

BASE_MODEL    = "Alibaba-NLP/gte-multilingual-base"
SEP_TOKEN     = "</s>"
MAX_LENGTH    = 8192
DEFAULT_MODEL = "eurollm-9b-instruct-2512"  # fixed, see script 17 -- not a comparison

TRAIN_FILES = {
    "en": "train_en.jsonl",
    "de": "train_de.jsonl",
    "sk": "train_sk_madlad_7b.jsonl",
}

LANGUAGES = list(TRAIN_FILES)


def load_pseudodocs(lang: str, model: str) -> dict[str, str]:
    path = os.path.join(PSEUDODOC_DIR, f"pseudodocs_{lang}_{model}.jsonl")
    pseudodocs: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pseudodocs[row["query_id"]] = row["pseudo_document"]
    return pseudodocs


def build_enriched_query(query: str, pseudo_document: str, tokenizer) -> tuple[str, bool]:
    """Join query + SEP + pseudo-document; trim words from the end (never the
    query) if over MAX_LENGTH.

    Returns (enriched_query, was_trimmed).
    """
    words = pseudo_document.split()
    enriched = f"{query} {SEP_TOKEN} {' '.join(words)}"
    n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
    if n_tokens <= MAX_LENGTH:
        return enriched, False

    while len(words) > 1:
        words.pop()
        enriched = f"{query} {SEP_TOKEN} {' '.join(words)}"
        n_tokens = len(tokenizer(enriched, truncation=False)["input_ids"])
        if n_tokens <= MAX_LENGTH:
            break
    return enriched, True


def process_language(lang: str, model: str, tokenizer) -> None:
    train_path = os.path.join(DATA_DIR, TRAIN_FILES[lang])
    out_path   = os.path.join(ENRICHED_DIR, f"train_enriched_{lang}.jsonl")
    os.makedirs(ENRICHED_DIR, exist_ok=True)

    pseudodocs = load_pseudodocs(lang, model)
    print(f"\n  [{lang.upper()}] {len(pseudodocs):,} queries with pseudo-documents ({model})")

    n_written, n_missing, n_trimmed = 0, 0, 0
    with open(train_path, encoding="utf-8") as fin, open(out_path, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, desc=f"  Enriching {lang}", unit="rows"):
            row = json.loads(line)
            pseudo_doc = pseudodocs.get(row["query_id"])
            if pseudo_doc is None:
                n_missing += 1
                continue
            enriched, trimmed = build_enriched_query(row["query"], pseudo_doc, tokenizer)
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
        print(f"  Skipped {n_missing:,} rows with no matching pseudo-document entry.")
    print(f"  Trimmed pseudo-document for {n_trimmed:,} rows ({n_trimmed / max(n_written, 1):.2%}).")


def main():
    parser = argparse.ArgumentParser(description="Build enriched training queries for the pseudo-doc pipeline's Phase 1 teacher training.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None,
                         help="Only process this language (default: all three).")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                         help=f"Pseudo-document generation model to use (default: {DEFAULT_MODEL}).")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES

    print(f"Loading tokenizer: {BASE_MODEL}")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)

    for lang in langs:
        process_language(lang, args.model, tokenizer)


if __name__ == "__main__":
    main()
