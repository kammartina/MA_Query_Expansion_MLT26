"""
Build EN and DE JSONL training and evaluation files from mMARCO TSV files.

Reads the already-subsampled TSV files produced by 01_subsample_dataset.py
and writes one JSONL file per language / split using shared utilities from
scripts/utils/data_utils.py.

Input:
    data/subsampled/triples.train.ids.small.tsv
    data/subsampled/qrels.dev.tsv
    data/subsampled/en/english_queries.{train,dev}.tsv
    data/subsampled/en/english_collection.tsv
    data/subsampled/de/german_queries.{train,dev}.tsv
    data/subsampled/de/german_collection.tsv

Output:
    data/processed/train_en.jsonl    data/processed/dev_en.jsonl
    data/processed/train_de.jsonl    data/processed/dev_de.jsonl

Slovak JSONL files are produced at the end of 03_translate_slovak.py,
which reuses the same functions from data_utils.

Usage:
    python scripts/02_prepare_dataset.py [--max-train-rows N]   (default: no limit -- all rows in the subsampled triples file)
"""

import argparse
import os
import sys

# Allow imports from the scripts/ directory when run from the project root.
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_utils import (
    QRELS_DEV,
    TRIPLES,
    build_dev_jsonl,
    build_train_jsonl,
    read_qrels,
    read_triples,
)

LANGUAGES = {"en": "english", "de": "german"}


def main():
    parser = argparse.ArgumentParser(
        description="Build EN and DE JSONL files from mMARCO TSV files."
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Limit number of training triples to process from the subsampled triples file (default: no limit -- all rows in that file).",
    )
    args = parser.parse_args()

    print("Reading triples ...")
    triples, _, needed_pids = read_triples(TRIPLES, args.max_train_rows)

    print("\nReading dev qrels ...")
    qrels = read_qrels(QRELS_DEV)
    print(f"  {len(qrels):,} dev queries with relevance labels.")

    for lang_code, lang_name in LANGUAGES.items():
        print(f"\n{'='*60}")
        print(f" Language: {lang_code.upper()}")
        print(f"{'='*60}")
        build_train_jsonl(lang_code, lang_name, triples, needed_pids)
        build_dev_jsonl(lang_code, lang_name, qrels)

    print(f"\nDone.")


if __name__ == "__main__":
    from codecarbon import EmissionsTracker

    with EmissionsTracker(
        project_name="02_prepare_dataset",
        output_dir="logs/",
        output_file="emissions.csv",
        log_level="warning",
    ):
        main()
