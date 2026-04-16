"""
Subsample the mMARCO dataset and write subsets to data/subsampled/.

Creates smaller versions of all raw data files so that every downstream
script works on a manageable slice of the data.  After running this script
once, nothing else in the pipeline touches data/raw/.

Output structure
----------------
    data/subsampled/
    ├── triples.train.ids.small.tsv     random sample of --max-train-rows rows
    ├── qrels.dev.tsv                   copied as-is (needed for full eval)
    ├── qrels.dev.small.tsv             copied as-is
    ├── en/
    │   ├── english_queries.train.tsv   only queries used in subsampled triples
    │   ├── english_queries.dev.tsv     only queries used in qrels
    │   └── english_collection.tsv     passages from triples + qrels + distractors
    └── de/
        ├── german_queries.train.tsv
        ├── german_queries.dev.tsv
        └── german_collection.tsv

A small metadata.json is also written to data/subsampled/ documenting the
parameters used, so the subset can be regenerated identically if needed.

Why distractors in the collection?
-----------------------------------
Retrieval metrics (MRR@10, nDCG@10, Recall@100) require the model to search
through a realistically large corpus.  Including ~500 K random passages that
are not relevant to any query makes retrieval non-trivial, so evaluation
scores are meaningful.

Usage
-----
    python scripts/01_subsample_dataset.py [--max-train-rows N]
                                           [--n-distractors N]
                                           [--seed N]
"""

import argparse
import json
import os
import random
import shutil
import sys

from tqdm import tqdm

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

RAW_DIR = os.path.join("data", "raw")
OUT_DIR = os.path.join("data", "subsampled")

RAW_TRIPLES   = os.path.join("data", "raw", "triples.train.ids.small.tsv")
RAW_QRELS_DEV = os.path.join("data", "raw", "qrels.dev.tsv")
RAW_QRELS_SMALL = os.path.join("data", "raw", "qrels.dev.small.tsv")

LANGUAGES = {
    "en": "english",
    "de": "german",
}


# ---------------------------------------------------------------------------
# Step 1 — triples
# ---------------------------------------------------------------------------

def subsample_triples(max_rows: int | None, seed: int) -> tuple[set[str], set[str]]:
    """Randomly sample max_rows triples and return (query_ids, passage_ids) seen.

    Uses reservoir sampling (Algorithm R) to draw a uniform random sample in a
    single pass without loading the full 39.8 M-row file into memory.  This
    ensures the sampled triples cover the full range of topics in the dataset
    rather than just those that appear at the top of the file.
    """
    src = RAW_TRIPLES
    dst = os.path.join(OUT_DIR, os.path.basename(src))
    rng = random.Random(seed)

    reservoir: list[str] = []
    with open(src, encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Sampling triples", unit="rows")):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if max_rows is None or len(reservoir) < max_rows:
                reservoir.append(line)
            else:
                j = rng.randint(0, i)
                if j < max_rows:
                    reservoir[j] = line

    query_ids:   set[str] = set()
    passage_ids: set[str] = set()

    print(f"Writing {len(reservoir):,} sampled triples → {dst}")
    with open(dst, "w", encoding="utf-8") as fout:
        for line in reservoir:
            parts = line.rstrip("\n").split("\t")
            fout.write(line)
            query_ids.add(parts[0])
            passage_ids.add(parts[1])
            passage_ids.add(parts[2])

    print(f"  {len(query_ids):,} unique train query IDs")
    print(f"  {len(passage_ids):,} unique passage IDs from triples")
    return query_ids, passage_ids


# ---------------------------------------------------------------------------
# Step 2 — qrels
# ---------------------------------------------------------------------------

def copy_qrels() -> set[str]:
    """Copy qrels files unchanged and return passage IDs referenced."""
    passage_ids: set[str] = set()

    for src in [RAW_QRELS_DEV, RAW_QRELS_SMALL]:
        if not os.path.exists(src):
            print(f"  [SKIP] {src} not found.")
            continue
        dst = os.path.join(OUT_DIR, os.path.basename(src))
        shutil.copy2(src, dst)
        print(f"Copied {src} → {dst}")

        with open(dst, encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t")
                if len(parts) >= 3:
                    passage_ids.add(parts[2])

    print(f"  {len(passage_ids):,} unique passage IDs from qrels")
    return passage_ids


# ---------------------------------------------------------------------------
# Step 3 — query files
# ---------------------------------------------------------------------------

def filter_queries(lang_code: str, lang_name: str, train_qids: set[str]) -> None:
    """Write subsampled query TSVs containing only the needed query IDs."""
    lang_out = os.path.join(OUT_DIR, lang_code)
    os.makedirs(lang_out, exist_ok=True)

    # Training queries — only those referenced by subsampled triples
    for split, allowed_ids in [
        ("train", train_qids),
        ("dev",   None),           # keep all dev queries for full evaluation
    ]:
        src = os.path.join(RAW_DIR, lang_code, f"{lang_name}_queries.{split}.tsv")
        dst = os.path.join(lang_out, f"{lang_name}_queries.{split}.tsv")

        if not os.path.exists(src):
            print(f"  [SKIP] {src} not found.")
            continue

        written = 0
        with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
            for line in fin:
                qid = line.split("\t", 1)[0]
                if allowed_ids is None or qid in allowed_ids:
                    fout.write(line)
                    written += 1

        label = f"filtered to {written:,}" if allowed_ids else f"copied ({written:,})"
        print(f"  {lang_code} {split} queries: {label} → {dst}")


# ---------------------------------------------------------------------------
# Step 4 — collection (passages)
# ---------------------------------------------------------------------------

def subsample_collection(
    lang_code: str,
    lang_name: str,
    required_pids: set[str],
    n_distractors: int,
    seed: int,
) -> None:
    """Write a subsampled collection TSV with required passages + distractors."""
    src = os.path.join(RAW_DIR, lang_code, f"{lang_name}_collection.tsv")
    dst = os.path.join(OUT_DIR, lang_code, f"{lang_name}_collection.tsv")

    if not os.path.exists(src):
        print(f"  [SKIP] {src} not found.")
        return

    # First pass: collect distractor candidates (IDs not already required).
    print(f"\n  Scanning {lang_code} collection for distractor candidates ...")
    candidates: list[str] = []
    with open(src, encoding="utf-8") as f:
        for line in tqdm(f, unit="lines"):
            pid = line.split("\t", 1)[0]
            if pid not in required_pids:
                candidates.append(pid)

    n_sample = min(n_distractors, len(candidates))
    distractor_pids = set(random.Random(seed).sample(candidates, n_sample))
    print(f"  Sampled {len(distractor_pids):,} distractors (seed={seed}).")

    pool = required_pids | distractor_pids

    # Second pass: write only pooled passages.
    print(f"  Writing subsampled {lang_code} collection ...")
    written = 0
    with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
        for line in tqdm(fin, unit="lines"):
            pid = line.split("\t", 1)[0]
            if pid in pool:
                fout.write(line)
                written += 1

    print(f"  {written:,} passages written → {dst}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Subsample mMARCO dataset into data/subsampled/."
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=2_000_000,
        help="Number of training triples to keep (default: 2 000 000).",
    )
    parser.add_argument(
        "--n-distractors",
        type=int,
        default=500_000,
        help="Number of distractor passages to add to the collection (default: 500 000).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for distractor sampling (default: 42).",
    )
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    for lang_code in LANGUAGES:
        os.makedirs(os.path.join(OUT_DIR, lang_code), exist_ok=True)

    # 1. Triples
    print(f"\n{'='*60}\n Triples\n{'='*60}")
    train_qids, train_pids = subsample_triples(args.max_train_rows, args.seed)

    # 2. Qrels (copied unchanged; collect passage IDs for the collection)
    print(f"\n{'='*60}\n Qrels\n{'='*60}")
    qrel_pids = copy_qrels()

    # Passages that must be in the collection regardless of distractors
    required_pids = train_pids | qrel_pids

    # 3. Query files
    print(f"\n{'='*60}\n Query files\n{'='*60}")
    for lang_code, lang_name in LANGUAGES.items():
        filter_queries(lang_code, lang_name, train_qids)

    # 4. Collection files
    print(f"\n{'='*60}\n Collections\n{'='*60}")
    for lang_code, lang_name in LANGUAGES.items():
        subsample_collection(lang_code, lang_name, required_pids, args.n_distractors, args.seed)

    # 5. Save metadata
    metadata = {
        "max_train_rows":        args.max_train_rows,
        "n_distractors":         args.n_distractors,
        "seed":                  args.seed,
        "n_train_queries":       len(train_qids),
        "n_required_passages":   len(required_pids),
    }
    meta_path = os.path.join(OUT_DIR, "metadata.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    print(f"\n{'='*60}")
    print(f"  Training triples  : {args.max_train_rows:>10,}")
    print(f"  Training queries  : {len(train_qids):>10,}")
    print(f"  Required passages : {len(required_pids):>10,}")
    print(f"  Distractors       : {args.n_distractors:>10,}")
    print(f"  Seed              : {args.seed}")
    print(f"  Output            : {os.path.abspath(OUT_DIR)}/")
    print(f"{'='*60}")
    print(
        "\nNext steps:\n"
        "  python scripts/02_prepare_dataset.py\n"
        "  python scripts/03_translate_slovak.py\n"
    )


if __name__ == "__main__":
    from codecarbon import EmissionsTracker

    with EmissionsTracker(
        project_name="01_subsample_dataset",
        output_dir="logs/",
        output_file="emissions.csv",
        log_level="warning",
    ):
        main()
