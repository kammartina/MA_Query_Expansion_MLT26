
"""
Build FAISS indexes over the evaluation corpus (PROJECT_PIPELINE.md §9).

Encodes every passage in the full evaluation corpus (script 01's 201,642-passage
collection per language: required passages + 100,000 distractors) through the
frozen teacher's passage encoder, and builds one FAISS index per language.

Built ONCE, reused by every student variant: all four variants (§8.3) share
the same frozen passage encoder (frozen since the end of Phase 1), so the
passage-side embeddings -- and therefore the index -- never change across
variants. Only the query side differs per variant at evaluation time.

Uses IndexFlatIP (exact inner-product search). gte-multilingual-base's
pipeline already L2-normalizes its output (verified earlier: cached
embedding norms were ~1.0), so inner product is equivalent to cosine
similarity here -- no separate normalization step needed, though
normalize_embeddings=True is passed anyway as a harmless safety net.

Input:
    models/teacher/                                        (frozen teacher, script 10)
    data/subsampled/en/english_collection.tsv               201,642 passages
    data/subsampled/de/german_collection.tsv                201,642 passages
    data/subsampled/sk_madlad_7b/slovak_madlad_7b_collection.tsv   201,642 passages

Output:
    indexes/faiss_en.index / faiss_en_ids.json
    indexes/faiss_de.index / faiss_de_ids.json
    indexes/faiss_sk.index / faiss_sk_ids.json
    (each _ids.json is a list mapping FAISS row position -> original passage_id,
    since FAISS itself only ever returns positional indices, not our string IDs)

Usage:
    python scripts/14_build_faiss_index.py
    python scripts/14_build_faiss_index.py --lang en --limit 1000   # smoke test
    CUDA_VISIBLE_DEVICES=0 python scripts/14_build_faiss_index.py --batch-size 256
    python scripts/14_build_faiss_index.py --teacher-dir models/teacher_promptv3/ --index-prefix faiss_promptv3

    All implemented arguments:
        --lang          en|de|sk   only build this language's index, default: all three
        --batch-size    N          encoding batch size, default: 256
        --limit         N          only index the first N passages per language -- smoke-testing only
        --teacher-dir   PATH       frozen teacher checkpoint, default: models/teacher/
        --index-prefix  PREFIX     output filename prefix, default: faiss
                                    (writes indexes/{prefix}_{lang}.index and {prefix}_{lang}_ids.json)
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
TEACHER_DIR    = os.path.join(ROOT, "models", "teacher")
INDEXES_DIR    = os.path.join(ROOT, "indexes")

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


def build_index(lang: str, model: SentenceTransformer, batch_size: int, limit: int | None, index_prefix: str) -> None:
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
    index.add(all_embeddings) # type: ignore

    os.makedirs(INDEXES_DIR, exist_ok=True)
    index_path = os.path.join(INDEXES_DIR, f"{index_prefix}_{lang}.index")
    ids_path = os.path.join(INDEXES_DIR, f"{index_prefix}_{lang}_ids.json")

    faiss.write_index(index, index_path)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    print(f"  Wrote {index_path} ({index.ntotal:,} vectors)")
    print(f"  Wrote {ids_path}")


def main():
    parser = argparse.ArgumentParser(description="Build FAISS indexes over the evaluation corpus (one per language, built once).")
    parser.add_argument("--lang", choices=LANGUAGES, default=None, help="Only build this language's index (default: all three).")
    parser.add_argument("--batch-size", type=int, default=256, help="Encoding batch size (default: 256, matching §9.2).")
    parser.add_argument("--limit", type=int, default=None, help="Only index the first N passages per language -- for smoke-testing, not real use.")
    parser.add_argument("--teacher-dir", default=TEACHER_DIR, help=f"Frozen teacher checkpoint (default: {TEACHER_DIR}).")
    parser.add_argument("--index-prefix", default="faiss", help="Output filename prefix (default: faiss); writes indexes/{prefix}_{lang}.index and {prefix}_{lang}_ids.json.")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES

    print(f"Loading frozen teacher: {args.teacher_dir}")
    model = SentenceTransformer(args.teacher_dir, trust_remote_code=True)
    model.eval()

    for lang in langs:
        build_index(lang, model, args.batch_size, args.limit, args.index_prefix)


if __name__ == "__main__":
    main()
