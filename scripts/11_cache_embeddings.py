
"""
Cache frozen teacher embeddings for every training query and passage.

Runs the frozen teacher (models/teacher/, from script 10) over every unique
training query (enriched_query) and every unique training passage (positive +
negative) ONCE, and saves the resulting vectors to disk. These become the
frozen targets Phase 2 (student distillation) trains against -- never
recomputed, since the teacher must stay frozen for the targets to stay
stable (PROJECT_PIPELINE.md §7.5).

Critical design point: query_id and passage_id are reused IDENTICALLY across
EN/DE/SK -- translation preserves the original mMARCO IDs (§4.2), and this
was verified directly: all three languages share the exact same 45,887
query_ids and 94,842 passage_ids. A cache keyed by id alone would silently
collide across languages: each language's row would overwrite the previous
language's embedding for the same ID, discarding 2 of every 3 languages'
embeddings. Both caches here are therefore keyed by (language, id) tuples,
not id alone.

Queries and passages are deduplicated by (language, id) before encoding --
train_{lang}.jsonl has 50,000 rows but only 45,887 unique query_ids per
language (some queries have multiple hard-negative rows), so each unique
enriched_query is only encoded once, not once per row.

Input:
    models/teacher/ (or models/teacher_{tag}/ if --tag is set)     (frozen teacher, script 10)
    data/enriched/train_enriched_{en,de,sk}.jsonl, or
    data/enriched/train_enriched_{en,de,sk}_{tag}.jsonl if --tag is set   (enriched_query, §6.2)
    data/processed/train_{en,de,sk_madlad_7b}.jsonl   (positive/negative passage text)

Output:
    cache/teacher_query_embeddings.pt      {(language, query_id): 768-dim tensor}
    cache/teacher_passage_embeddings.pt    {(language, passage_id): 768-dim tensor}
    (or cache/teacher_{tag}_query_embeddings.pt / cache/teacher_{tag}_passage_embeddings.pt
    if --tag is set)

Usage:
    python scripts/11_cache_embeddings.py
    CUDA_VISIBLE_DEVICES=2 python scripts/11_cache_embeddings.py --batch-size 256
    python scripts/11_cache_embeddings.py --tag promptv3   # reads train_enriched_*_promptv3.jsonl and
                                                            # models/teacher_promptv3/ by default, writes
                                                            # cache/teacher_promptv3_{query,passage}_embeddings.pt

    All implemented arguments:
        --batch-size   N     encoding batch size, default: 256
        --tag          TAG   identifies which teacher/enriched-queries run to cache, e.g. 'promptv3';
                              default: none (reads the unsuffixed v1 files/teacher). Also sets the
                              default --teacher-dir and output cache filenames to match, so one flag
                              keeps input, teacher checkpoint, and output cache all in sync.
        --teacher-dir  PATH  frozen teacher checkpoint to load, default: models/teacher/ (or
                              models/teacher_{tag}/ if --tag is set); overrides the --tag-derived
                              default when given
"""

import argparse
import json
import os

import torch
from sentence_transformers import SentenceTransformer

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENRICHED_DIR  = os.path.join(ROOT, "data", "enriched")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
TEACHER_DIR   = os.path.join(ROOT, "models", "teacher")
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


def collect_unique_queries(tag: str | None) -> tuple[list, list]:
    """Return (keys, texts): one entry per unique (language, query_id) -> enriched_query."""
    suffix = f"_{tag}" if tag else ""
    seen: dict[tuple[str, str], str] = {}
    for lang in LANGUAGES:
        path = os.path.join(ENRICHED_DIR, f"train_enriched_{lang}{suffix}.jsonl")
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
    parser = argparse.ArgumentParser(description="Cache frozen teacher embeddings for Phase 2 distillation.")
    parser.add_argument("--batch-size", type=int, default=256, help="Encoding batch size (default: 256).")
    parser.add_argument("--tag", default=None,
                         help="Identifies which teacher/enriched-queries run to cache, e.g. 'promptv3' "
                              "(reads train_enriched_*_promptv3.jsonl and defaults --teacher-dir to "
                              "models/teacher_promptv3/). Also prefixes the output cache filenames. "
                              "Default: none, reads the unsuffixed v1 files/teacher and writes "
                              "cache/teacher_{query,passage}_embeddings.pt.")
    parser.add_argument("--teacher-dir", default=None,
                         help=f"Frozen teacher checkpoint (default: {TEACHER_DIR}, or models/teacher_{{tag}}/ "
                              "if --tag is set). Overrides the --tag-derived default when given.")
    args = parser.parse_args()

    teacher_dir = args.teacher_dir or (os.path.join(ROOT, "models", f"teacher_{args.tag}") if args.tag else TEACHER_DIR)
    cache_prefix = f"teacher_{args.tag}" if args.tag else "teacher"

    os.makedirs(CACHE_DIR, exist_ok=True)

    print(f"Loading frozen teacher: {teacher_dir}")
    model = SentenceTransformer(teacher_dir, trust_remote_code=True)
    model.eval()

    print("\nCollecting unique (language, query_id) -> enriched_query pairs...")
    query_keys, query_texts = collect_unique_queries(args.tag)
    print(f"  {len(query_keys):,} unique queries across {len(LANGUAGES)} languages")

    print("\nEncoding queries...")
    query_cache = encode_and_cache(model, query_keys, query_texts, args.batch_size)
    query_out = os.path.join(CACHE_DIR, f"{cache_prefix}_query_embeddings.pt")
    torch.save(query_cache, query_out)
    print(f"  Saved {len(query_cache):,} query embeddings -> {query_out}")

    print("\nCollecting unique (language, passage_id) -> passage text pairs...")
    passage_keys, passage_texts = collect_unique_passages()
    print(f"  {len(passage_keys):,} unique passages across {len(LANGUAGES)} languages")

    print("\nEncoding passages...")
    passage_cache = encode_and_cache(model, passage_keys, passage_texts, args.batch_size)
    passage_out = os.path.join(CACHE_DIR, f"{cache_prefix}_passage_embeddings.pt")
    torch.save(passage_cache, passage_out)
    print(f"  Saved {len(passage_cache):,} passage embeddings -> {passage_out}")


if __name__ == "__main__":
    main()
