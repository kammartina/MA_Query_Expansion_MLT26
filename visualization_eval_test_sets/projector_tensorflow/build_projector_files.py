"""
Build the two files needed to load the eval sets' EN/DE/SK query embeddings
into TensorFlow's Embedding Projector (https://projector.tensorflow.org),
for visually spotting mistranslated queries by where they land in space.

Complements translation_fidelity_check/ (same folder level, in
visualization_eval_test_sets/): that script gives a per-query similarity
number and flags outliers by Tukey's IQR fence -- a precise, threshold-based
answer to "how many queries are affected". This one is exploratory: it puts
every query's EN, DE and SK embedding into one shared 3D space so you can see
WHERE a mistranslated query actually lands, not just THAT it's an outlier.

A faithful translation puts its EN/DE/SK points almost on top of each other
-- a tight triplet -- because the encoder maps "same meaning, different
language" to nearly the same location. A mistranslated one (e.g. query
394200's SK text asks about Bratislava/Slovakia while its EN/DE text asks
about Cincinnati/Kentucky) will show its SK point stranded away from its own
EN/DE siblings, sitting instead inside whatever topic cluster it actually
belongs to -- which can reveal whether errors are one-off or cluster
together (suggesting a systematic translation-step failure).

Written independently of translation_fidelity_check/ (encodes fresh rather
than reading its CSV) so either folder can be run on its own.

Input:
    data/processed/{dev,test}_en.jsonl
    data/processed/{dev,test}_de.jsonl
    data/processed/{dev,test}_sk_madlad_7b.jsonl

Output:
    vectors.tsv   -- one row per query, tab-separated embedding values, no header
    metadata.tsv  -- one row per query (same order): query_id, language, split,
                     query text, similarity to the EN version of the same query_id
                     (blank for EN's own rows, since similarity-to-itself is not
                     meaningful to color by)
    Both files are the exact format the Embedding Projector's "Load" button expects.

Usage:
    python visualization_eval_test_sets/projector_tensorflow/build_projector_files.py \
        2>&1 | tee logs/build_projector_files.log

Arguments:
    --splits      dev test   which splits to include, default: both
    --langs       de sk      which non-English languages to include, default: both
    --batch-size  N          encoding batch size, default: 128

Then open https://projector.tensorflow.org, click "Load" in the left sidebar,
and choose vectors.tsv for the first file picker and metadata.tsv for the
second. Runs entirely in your browser -- nothing is uploaded to a server.
"""

import argparse
import json
import os

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))   # visualization_eval_test_sets/<subfolder>/ -> repo root
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = SCRIPT_DIR

BASE_MODEL = "Alibaba-NLP/gte-multilingual-base"   # scripts/16_evaluate_dev.py:82, the pipeline's evaluation encoder

SPLIT_FILES = {
    "dev":  {"en": "dev_en.jsonl",  "de": "dev_de.jsonl",  "sk": "dev_sk_madlad_7b.jsonl"},
    "test": {"en": "test_en.jsonl", "de": "test_de.jsonl", "sk": "test_sk_madlad_7b.jsonl"},
}


def load_queries(path: str) -> dict[str, str]:
    queries = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[row["query_id"]] = row["query"]
    return queries


def encode(model: SentenceTransformer, texts: list[str], batch_size: int) -> np.ndarray:
    """scripts/16_evaluate_dev.py:143-149. Normalised, so a dot product is cosine."""
    with torch.no_grad():
        return model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")


def clean(text: str) -> str:
    """metadata.tsv is tab-separated -- strip any embedded tabs/newlines so a
    query can never be mistaken for a column break."""
    return " ".join(text.split())


def build_split(model: SentenceTransformer, split: str, langs: list[str], batch_size: int):
    """Returns (embeddings, metadata_rows) for one split, EN plus each requested language."""
    files = SPLIT_FILES[split]
    en_queries = load_queries(os.path.join(PROCESSED_DIR, files["en"]))
    qids = list(en_queries)
    print(f"[{split}] {len(qids):,} EN queries")

    en_embs = encode(model, [en_queries[q] for q in qids], batch_size)
    all_embs = [en_embs]
    all_meta = [
        {"query_id": qid, "language": "EN", "split": split, "query": clean(en_queries[qid]), "sim_to_en": ""}
        for qid in qids
    ]

    for lang in langs:
        lang_queries = load_queries(os.path.join(PROCESSED_DIR, files[lang]))
        present = [q for q in qids if q in lang_queries]
        missing = len(qids) - len(present)
        if missing:
            print(f"  WARNING: {missing} query_ids missing from {lang.upper()} -- skipped")

        lang_embs = encode(model, [lang_queries[q] for q in present], batch_size)
        en_subset = en_embs[[qids.index(q) for q in present]]
        sims = np.sum(en_subset * lang_embs, axis=1)   # normalised -> dot product == cosine

        all_embs.append(lang_embs)
        all_meta.extend(
            {
                "query_id": qid, "language": lang.upper(), "split": split,
                "query": clean(lang_queries[qid]), "sim_to_en": f"{sim:.4f}",
            }
            for qid, sim in zip(present, sims)
        )

    return np.concatenate(all_embs, axis=0), all_meta


def main():
    parser = argparse.ArgumentParser(
        description="Build vectors.tsv + metadata.tsv for the TensorFlow Embedding "
                    "Projector, from the eval sets' EN/DE/SK query embeddings.")
    parser.add_argument("--splits", nargs="+", default=list(SPLIT_FILES), choices=list(SPLIT_FILES))
    parser.add_argument("--langs", nargs="+", default=["de", "sk"], choices=["de", "sk"])
    parser.add_argument("--batch-size", type=int, default=128, help="Encoding batch size (default: 128).")
    args = parser.parse_args()

    print(f"Loading encoder: {BASE_MODEL}")
    model = SentenceTransformer(BASE_MODEL, trust_remote_code=True)
    model.eval()

    all_embs, all_meta = [], []
    for split in args.splits:
        embs, meta = build_split(model, split, args.langs, args.batch_size)
        all_embs.append(embs)
        all_meta.extend(meta)
    embeddings = np.concatenate(all_embs, axis=0)

    vectors_path = os.path.join(OUT_DIR, "vectors.tsv")
    np.savetxt(vectors_path, embeddings, delimiter="\t", fmt="%.6f")
    print(f"\nWrote {vectors_path}  ({embeddings.shape[0]:,} rows x {embeddings.shape[1]} dims)")

    metadata_path = os.path.join(OUT_DIR, "metadata.tsv")
    columns = ["query_id", "language", "split", "query", "sim_to_en"]
    with open(metadata_path, "w", encoding="utf-8") as f:
        f.write("\t".join(columns) + "\n")
        for row in all_meta:
            f.write("\t".join(str(row[c]) for c in columns) + "\n")
    print(f"Wrote {metadata_path}  ({len(all_meta):,} rows)")
    print("\nOpen https://projector.tensorflow.org -> Load (left sidebar) -> "
          "choose vectors.tsv, then metadata.tsv.")


if __name__ == "__main__":
    main()
