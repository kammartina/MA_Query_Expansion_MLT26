
"""
Build FAISS indexes over the evaluation corpus for the pseudo-doc pipeline
(PROJECT_PIPELINE.md §15.7, analog of script 14).

Identical procedure to script 14, substituting the pseudo-doc teacher
(models/teacher_pseudodoc/, script 21) for the keyword teacher. A separate
index is required rather than reusing indexes/faiss_*.index from script 14:
per §15.1, the pseudo-doc teacher is a SEPARATE fine-tuned encoder -- same
architecture, different weights -- so its passage embeddings live in a
different space than the keyword teacher's, even though the underlying
passages are identical.

Built ONCE, reused by all four pseudo-doc student variants (§15.6): they
share the same frozen pseudo-doc passage encoder (frozen since the end of
§15.4), so the passage-side embeddings -- and therefore the index -- never
change across variants. Only the query side differs per variant at
evaluation time.

Uses IndexFlatIP (exact inner-product search), matching script 14.
gte-multilingual-base's pipeline already L2-normalizes its output, so inner
product is equivalent to cosine similarity here -- no separate normalization
step needed, though normalize_embeddings=True is passed anyway as a
harmless safety net (same as script 14).

Input:
    models/teacher_pseudodoc/                                (frozen pseudo-doc teacher, script 21)
    data/subsampled/en/english_collection.tsv                 201,642 passages
    data/subsampled/de/german_collection.tsv                  201,642 passages
    data/subsampled/sk_madlad_7b/slovak_madlad_7b_collection.tsv   201,642 passages

Output:
    indexes/faiss_pseudodoc_en.index / faiss_pseudodoc_en_ids.json
    indexes/faiss_pseudodoc_de.index / faiss_pseudodoc_de_ids.json
    indexes/faiss_pseudodoc_sk.index / faiss_pseudodoc_sk_ids.json
    (each _ids.json is a list mapping FAISS row position -> original passage_id,
    since FAISS itself only ever returns positional indices, not our string IDs)

Usage:
    python scripts/24_build_faiss_index_pseudodoc.py
    python scripts/24_build_faiss_index_pseudodoc.py --lang en --limit 1000   # smoke test
    CUDA_VISIBLE_DEVICES=0 python scripts/24_build_faiss_index_pseudodoc.py --batch-size 256

    All implemented arguments:
        --lang         en|de|sk   only build this language's index, default: all three
        --batch-size   N          encoding batch size, default: 256
        --limit        N          only index the first N passages per language -- smoke-testing only
        --teacher-dir  PATH       frozen pseudo-doc teacher checkpoint, default: models/teacher_pseudodoc/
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
TEACHER_DIR    = os.path.join(ROOT, "models", "teacher_pseudodoc")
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
    index_path = os.path.join(INDEXES_DIR, f"faiss_pseudodoc_{lang}.index")
    ids_path = os.path.join(INDEXES_DIR, f"faiss_pseudodoc_{lang}_ids.json")

    faiss.write_index(index, index_path)
    with open(ids_path, "w", encoding="utf-8") as f:
        json.dump(ids, f)

    print(f"  Wrote {index_path} ({index.ntotal:,} vectors)")
    print(f"  Wrote {ids_path}")


def main():
    parser = argparse.ArgumentParser(description="Build FAISS indexes over the evaluation corpus for the pseudo-doc pipeline (one per language, built once).")
    parser.add_argument("--lang", choices=LANGUAGES, default=None, help="Only build this language's index (default: all three).")
    parser.add_argument("--batch-size", type=int, default=256, help="Encoding batch size (default: 256, matching script 14).")
    parser.add_argument("--limit", type=int, default=None, help="Only index the first N passages per language -- for smoke-testing, not real use.")
    parser.add_argument("--teacher-dir", default=TEACHER_DIR, help=f"Frozen pseudo-doc teacher checkpoint (default: {TEACHER_DIR}).")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES

    print(f"Loading frozen pseudo-doc teacher: {args.teacher_dir}")
    model = SentenceTransformer(args.teacher_dir, trust_remote_code=True)
    model.eval()

    for lang in langs:
        build_index(lang, model, args.batch_size, args.limit)


if __name__ == "__main__":
    main()
