"""
Subsample the mMARCO dataset and write subsets to data/subsampled/.

Creates smaller versions of all raw data files so that every downstream
script works on a manageable slice of the data.  After running this script
once, nothing else in the pipeline touches data/raw/.

Input
-----
    data/raw/triples.train.ids.small.tsv          (query_id, pos_id, neg_id) triples
    data/raw/qrels.dev.tsv                         full official dev qrels
    data/raw/qrels.dev.small.tsv                   small dev qrels variant
    data/raw/en/english_queries.{train,dev}.tsv
    data/raw/en/english_collection.tsv
    data/raw/de/german_queries.{train,dev}.tsv
    data/raw/de/german_collection.tsv

Output structure
----------------
    data/subsampled/
    ├── triples.train.ids.small.tsv     random sample of --max-train-rows rows
    ├── qrels.dev.tsv                   filtered to passages present in valid_pids
    ├── qrels.dev.small.tsv             filtered the same way (NOT copied as-is)
    ├── en/
    │   ├── english_queries.train.tsv   only queries used in subsampled triples
    │   ├── english_queries.dev.tsv     only queries whose relevant passage survived the qrels filter above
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
through a realistically large corpus.  Including a large pool of random
passages that are not relevant to any query makes retrieval non-trivial, so
evaluation scores are meaningful.

Usage
-----
    python scripts/01_subsample_dataset.py [--max-train-rows N]   (default: 2000000)
                                           [--n-distractors N]     (default: 500000)
                                           [--seed N]              (default: 42)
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

def load_collection_ids(lang_code: str, lang_name: str) -> set[str]:
    """Return the set of passage IDs present in a raw collection file."""
    path = os.path.join(RAW_DIR, lang_code, f"{lang_name}_collection.tsv")
    ids: set[str] = set()
    if not os.path.exists(path):
        print(f"  [WARN] {path} not found — skipping ID filter for {lang_code}.")
        return ids
    with open(path, encoding="utf-8") as f:
        for line in tqdm(f, desc=f"Loading {lang_code} passage IDs", unit="lines"):
            pid = line.split("\t", 1)[0]
            ids.add(pid)
    print(f"  {len(ids):,} passage IDs loaded from {lang_code} collection.")
    return ids


def subsample_triples(
    max_rows: int | None, seed: int, valid_pids: set[str] | None = None
) -> tuple[set[str], set[str]]:
    """Randomly sample max_rows triples and return (query_ids, passage_ids) seen.

    Uses reservoir sampling (Algorithm R) over only the valid triples (those
    whose positive and negative passage IDs both exist in valid_pids).  This
    guarantees every selected triple is fully usable for training.
    """
    src = RAW_TRIPLES
    dst = os.path.join(OUT_DIR, os.path.basename(src))
    rng = random.Random(seed)

    reservoir: list[str] = []
    valid_seen = 0
    with open(src, encoding="utf-8") as f:
        for line in tqdm(f, desc="Sampling triples", unit="rows"):
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            if valid_pids is not None and (
                parts[1] not in valid_pids or parts[2] not in valid_pids
            ):
                continue  # skip triples with missing passages
            if max_rows is None or len(reservoir) < max_rows:
                reservoir.append(line)
            else:
                j = rng.randint(0, valid_seen)
                if j < max_rows:
                    reservoir[j] = line
            valid_seen += 1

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

def copy_qrels(valid_pids: set[str] | None = None) -> tuple[set[str], set[str]]:
    """Filter qrels to passages present in valid_pids; return (passage_ids, query_ids)."""
    passage_ids: set[str] = set()
    query_ids:   set[str] = set()

    for src in [RAW_QRELS_DEV, RAW_QRELS_SMALL]:
        if not os.path.exists(src):
            print(f"  [SKIP] {src} not found.")
            continue
        dst = os.path.join(OUT_DIR, os.path.basename(src))

        kept = 0
        skipped = 0
        with open(src, encoding="utf-8") as fin, open(dst, "w", encoding="utf-8") as fout:
            for line in fin:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 3:
                    continue
                pid = parts[2]
                if valid_pids is not None and pid not in valid_pids:
                    skipped += 1
                    continue
                fout.write(line)
                passage_ids.add(pid)
                query_ids.add(parts[0])
                kept += 1

        print(f"Filtered {src} → {dst}  (kept {kept:,}, skipped {skipped:,})")

    print(f"  {len(passage_ids):,} unique passage IDs from qrels")
    print(f"  {len(query_ids):,} unique dev query IDs with a relevant passage")
    return passage_ids, query_ids


# ---------------------------------------------------------------------------
# Step 3 — query files
# ---------------------------------------------------------------------------

def filter_queries(
    lang_code: str, lang_name: str, train_qids: set[str], dev_qids: set[str] | None = None
) -> None:
    """Write subsampled query TSVs containing only the needed query IDs."""
    lang_out = os.path.join(OUT_DIR, lang_code)
    os.makedirs(lang_out, exist_ok=True)

    for split, allowed_ids in [
        ("train", train_qids),
        ("dev",   dev_qids),   # only queries whose relevant passage is in the corpus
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

    # 1. Triples — pre-load passage IDs so only fully usable triples are kept
    print(f"\n{'='*60}\n Loading passage ID sets for triple filtering\n{'='*60}")
    valid_pids: set[str] | None = None
    for lang_code, lang_name in LANGUAGES.items():
        ids = load_collection_ids(lang_code, lang_name)
        if ids:
            valid_pids = ids if valid_pids is None else valid_pids & ids
    print(f"  {len(valid_pids):,} passage IDs present in all language collections.")

    print(f"\n{'='*60}\n Triples\n{'='*60}")
    train_qids, train_pids = subsample_triples(args.max_train_rows, args.seed, valid_pids)

    # 2. Qrels — filtered to passages that exist in the raw collections
    print(f"\n{'='*60}\n Qrels\n{'='*60}")
    qrel_pids, dev_qids = copy_qrels(valid_pids)

    # Passages that must be in the collection regardless of distractors
    required_pids = train_pids | qrel_pids

    # 3. Query files
    print(f"\n{'='*60}\n Query files\n{'='*60}")
    for lang_code, lang_name in LANGUAGES.items():
        filter_queries(lang_code, lang_name, train_qids, dev_qids)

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
        "n_dev_queries":         len(dev_qids),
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
