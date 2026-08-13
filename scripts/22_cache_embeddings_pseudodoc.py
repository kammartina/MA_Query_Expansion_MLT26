
"""
Cache frozen pseudo-doc teacher embeddings for every training query and
passage (PROJECT_PIPELINE.md §15.5, analog of script 11).

Runs the frozen pseudo-doc teacher (models/teacher_pseudodoc/, from script 21)
over every unique training query (enriched_query) and every unique training
passage (positive + negative) ONCE, and saves the resulting vectors to disk.
These become the frozen targets the pseudo-doc pipeline's Phase 2 (script 23)
trains against -- never recomputed, since the teacher must stay frozen for
the targets to stay stable (§7.5).

Same critical design point as script 11: query_id and passage_id are reused
IDENTICALLY across EN/DE/SK, so both caches are keyed by (language, id)
tuples, not id alone, to avoid silently colliding across languages.

Input:
    models/teacher_pseudodoc/                                  (frozen teacher, script 21)
    data/enriched_pseudodoc/train_enriched_{en,de,sk}.jsonl     (enriched_query, script 20)
    data/processed/train_{en,de,sk_madlad_7b}.jsonl              (positive/negative passage text)

Output:
    cache/teacher_pseudodoc_query_embeddings.pt      {(language, query_id): 768-dim tensor}
    cache/teacher_pseudodoc_passage_embeddings.pt    {(language, passage_id): 768-dim tensor}

Usage:
    python scripts/22_cache_embeddings_pseudodoc.py
    CUDA_VISIBLE_DEVICES=2 python scripts/22_cache_embeddings_pseudodoc.py --batch-size 256

    All implemented arguments:
        --batch-size   N     encoding batch size, default: 256
        --teacher-dir  PATH  frozen teacher checkpoint to load, default: models/teacher_pseudodoc/
"""

import argparse
import json
import os

import torch
from sentence_transformers import SentenceTransformer

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENRICHED_DIR  = os.path.join(ROOT, "data", "enriched_pseudodoc")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
TEACHER_DIR   = os.path.join(ROOT, "models", "teacher_pseudodoc")
CACHE_DIR     = os.path.join(ROOT, "cache")

TRAIN_ENRICHED_FILES = {
    "en": "train_enriched_en.jsonl",
    "de": "train_enriched_de.jsonl",
    "sk": "train_enriched_sk.jsonl",
}
TRAIN_PROCESSED_FILES = {
    "en": "train_en.jsonl",
    "de": "train_de.jsonl",
    "sk": "train_sk_madlad_7b.jsonl",
}
LANGUAGES = list(TRAIN_ENRICHED_FILES)


def collect_unique_queries() -> tuple[list, list]:
    """Return (keys, texts): one entry per unique (language, query_id) -> enriched_query."""
    seen: dict[tuple[str, str], str] = {}
    for lang in LANGUAGES:
        path = os.path.join(ENRICHED_DIR, TRAIN_ENRICHED_FILES[lang])
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                seen.setdefault((lang, row["query_id"]), row["enriched_query"])
    keys = list(seen.keys())
    return keys, [seen[k] for k in keys]


def collect_unique_passages() -> tuple[list, list]:
    """Return (keys, texts): one entry per unique (language, passage_id) -> passage text."""
    seen: dict[tuple[str, str], str] = {}
    for lang in LANGUAGES:
        path = os.path.join(PROCESSED_DIR, TRAIN_PROCESSED_FILES[lang])
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                pos = row["positive_passage"]
                seen.setdefault((lang, pos["id"]), pos["text"])
                for neg in row["negative_passages"]:
                    seen.setdefault((lang, neg["id"]), neg["text"])
    keys = list(seen.keys())
    return keys, [seen[k] for k in keys]


def encode_and_cache(model: SentenceTransformer, keys: list, texts: list, batch_size: int) -> dict:
    with torch.no_grad():
        embeddings = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_tensor=True,
            show_progress_bar=True,
        )
    return {key: emb.cpu() for key, emb in zip(keys, embeddings)}


def main():
    parser = argparse.ArgumentParser(description="Cache frozen pseudo-doc teacher embeddings for Phase 2 distillation.")
    parser.add_argument("--batch-size", type=int, default=256, help="Encoding batch size (default: 256).")
    parser.add_argument("--teacher-dir", default=TEACHER_DIR, help=f"Frozen teacher checkpoint (default: {TEACHER_DIR}).")
    args = parser.parse_args()

    os.makedirs(CACHE_DIR, exist_ok=True)

    print(f"Loading frozen teacher: {args.teacher_dir}")
    model = SentenceTransformer(args.teacher_dir, trust_remote_code=True)
    model.eval()

    print("\nCollecting unique (language, query_id) -> enriched_query pairs...")
    query_keys, query_texts = collect_unique_queries()
    print(f"  {len(query_keys):,} unique queries across {len(LANGUAGES)} languages")

    print("\nEncoding queries...")
    query_cache = encode_and_cache(model, query_keys, query_texts, args.batch_size)
    query_out = os.path.join(CACHE_DIR, "teacher_pseudodoc_query_embeddings.pt")
    torch.save(query_cache, query_out)
    print(f"  Saved {len(query_cache):,} query embeddings -> {query_out}")

    print("\nCollecting unique (language, passage_id) -> passage text pairs...")
    passage_keys, passage_texts = collect_unique_passages()
    print(f"  {len(passage_keys):,} unique passages across {len(LANGUAGES)} languages")

    print("\nEncoding passages...")
    passage_cache = encode_and_cache(model, passage_keys, passage_texts, args.batch_size)
    passage_out = os.path.join(CACHE_DIR, "teacher_pseudodoc_passage_embeddings.pt")
    torch.save(passage_cache, passage_out)
    print(f"  Saved {len(passage_cache):,} passage embeddings -> {passage_out}")


if __name__ == "__main__":
    main()
