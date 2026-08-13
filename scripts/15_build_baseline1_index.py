
"""
Build FAISS indexes for Baseline 1 -- naive dense retriever, no fine-tuning
(PROJECT_PIPELINE.md §10).

Encodes the same full evaluation corpus as script 14 (script 01's 201,642-passage
collection per language: required passages + 100,000 distractors), but through
the off-the-shelf, un-fine-tuned base model instead of the frozen teacher.

A separate index is required here (rather than reusing indexes/faiss_*.index
from script 14): Baseline 1's passage encoder is the plain pretrained model,
not the Phase-1-fine-tuned teacher, so its passage embeddings live in a
different space and must be indexed separately. Query side at evaluation
time must also use this same off-the-shelf model, to keep query/passage
embeddings in a matching space.

This is the "absolute performance floor" baseline (§10): any improvement
from the four student variants over this demonstrates that fine-tuning --
and, per the thesis's Main RQ, synthetic contextual enrichment specifically
-- is beneficial.

Uses IndexFlatIP (exact inner-product search), matching script 14.
gte-multilingual-base's pipeline already L2-normalizes its output, so inner
product is equivalent to cosine similarity here -- no separate normalization
step needed, though normalize_embeddings=True is passed anyway as a
harmless safety net (same as script 14).

Input:
    Alibaba-NLP/gte-multilingual-base                        (pretrained, downloaded from HF Hub)
    data/subsampled/en/english_collection.tsv                 201,642 passages
    data/subsampled/de/german_collection.tsv                  201,642 passages
    data/subsampled/sk_madlad_7b/slovak_madlad_7b_collection.tsv   201,642 passages

Output:
    indexes/faiss_baseline1_en.index / faiss_baseline1_en_ids.json
    indexes/faiss_baseline1_de.index / faiss_baseline1_de_ids.json
    indexes/faiss_baseline1_sk.index / faiss_baseline1_sk_ids.json
    (each _ids.json is a list mapping FAISS row position -> original passage_id,
    since FAISS itself only ever returns positional indices, not our string IDs)

Usage:
    python scripts/15_build_baseline1_index.py
    python scripts/15_build_baseline1_index.py --lang en --limit 1000   # smoke test
    CUDA_VISIBLE_DEVICES=0 python scripts/15_build_baseline1_index.py --batch-size 256

    All implemented arguments:
        --lang        en|de|sk   only build this language's index, default: all three
        --batch-size  N          encoding batch size, default: 256
        --limit       N          only index the first N passages per language -- smoke-testing only
        --model-name  NAME       off-the-shelf model to encode with, default: Alibaba-NLP/gte-multilingual-base
"""

import argparse
import json
import os

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

ROOT           = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUBSAMPLED_DIR = os.path.join(ROOT, "data", "subsampled")
INDEXES_DIR    = os.path.join(ROOT, "indexes")
BASE_MODEL     = "Alibaba-NLP/gte-multilingual-base"

COLLECTION_FILES = {
    "en": os.path.join(SUBSAMPLED_DIR, "en", "english_collection.tsv"),
    "de": os.path.join(SUBSAMPLED_DIR, "de", "german_collection.tsv"),
    "sk": os.path.join(SUBSAMPLED_DIR, "sk_madlad_7b", "slovak_madlad_7b_collection.tsv"),
}
LANGUAGES = list(COLLECTION_FILES)


def load_collection(path: str, limit: int | None = None) -> tuple[list, list]:
    """Read a passage TSV (id \\t text). Returns (ids, texts)."""
    ids, texts = [], []
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) < 2:
                continue
            ids.append(parts[0])
            texts.append(parts[1])
            if limit is not None and len(ids) >= limit:
                break
    return ids, texts


def build_index(lang: str, model: SentenceTransformer, batch_size: int, limit: int | None) -> None:
    path = COLLECTION_FILES[lang]
    print(f"\n[{lang.upper()}] Loading collection: {path}")
    ids, texts = load_collection(path, limit)
    print(f"  {len(ids):,} passages" + (f" (limited to {limit:,} for smoke-testing)" if limit else ""))

    all_embeddings = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"  Encoding {lang}"):
        batch = texts[i:i + batch_size]
        embs = model.encode(batch, convert_to_numpy=True, normalize_embeddings=True)
        all_embeddings.append(embs)

    all_embeddings = np.vstack(all_embeddings).astype("float32")
    d = all_embeddings.shape[1]
    print(f"  Embedded {all_embeddings.shape[0]:,} passages, dim={d}")

    index = faiss.IndexFlatIP(d)
    index.add(all_embeddings)  # type: ignore

    os.makedirs(INDEXES_DIR, exist_ok=True)
    index_path = os.path.join(INDEXES_DIR, f"faiss_baseline1_{lang}.index")
    ids_path = os.path.join(INDEXES_DIR, f"faiss_baseline1_{lang}_ids.json")

    faiss.write_index(index, index_path)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    print(f"  Wrote {index_path} ({index.ntotal:,} vectors)")
    print(f"  Wrote {ids_path}")


def main():
    parser = argparse.ArgumentParser(description="Build Baseline 1 FAISS indexes (off-the-shelf model, no fine-tuning), one per language.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None, help="Only build this language's index (default: all three).")
    parser.add_argument("--batch-size", type=int, default=256, help="Encoding batch size (default: 256, matching script 14).")
    parser.add_argument("--limit", type=int, default=None, help="Only index the first N passages per language -- for smoke-testing, not real use.")
    parser.add_argument("--model-name", default=BASE_MODEL, help=f"Off-the-shelf model to encode with (default: {BASE_MODEL}).")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES

    print(f"Loading off-the-shelf base model: {args.model_name}")
    model = SentenceTransformer(args.model_name, trust_remote_code=True)
    model.eval()

    for lang in langs:
        build_index(lang, model, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
