"""
Prepare annotation templates for translation quality evaluation.

Takes the first N query IDs and N doc IDs from the **English** source files
(data/subsampled/en/), then looks those same IDs up in each of the 4 Slovak
translation systems' output (Helsinki-NLP, NLLB-1.3B, NLLB-3.3B, MADLAD-400-7B),
joining each with the corresponding English source text. Writes eight CSVs
ready for human DA (Direct Assessment) annotation.

The reference IDs are fixed from the English source specifically so the same
N query IDs and N doc IDs are used across all four models, keeping scores
directly comparable.

Input:
    data/subsampled/en/english_queries.dev.tsv
    data/subsampled/en/english_collection.tsv
    data/subsampled/sk_helsinki/slovak_helsinki_queries.dev.tsv / _collection.tsv
    data/subsampled/sk_nllb_1.3b/slovak_nllb_1.3b_queries.dev.tsv / _collection.tsv
    data/subsampled/sk_nllb_3.3b/slovak_nllb_3.3b_queries.dev.tsv / _collection.tsv
    data/subsampled/sk_madlad_7b/slovak_madlad_7b_queries.dev.tsv / _collection.tsv

Output files (annotation/translation_quality/templates/):
    queries_helsinki.csv
    queries_nllb-1.3b.csv
    queries_nllb-3.3b.csv
    queries_madlad-7b.csv
    docs_helsinki.csv
    docs_nllb-1.3b.csv
    docs_nllb-3.3b.csv
    docs_madlad-7b.csv

Usage:
    python scripts/04_prepare_translation_for_annotation.py [--n N]   (default: 100)
"""

import argparse
import csv
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_SUBSAMPLED = os.path.join(ROOT, "data", "subsampled")
OUT_DIR = os.path.join(ROOT, "annotation", "translation_quality", "templates")

SOURCES = {
    "helsinki": {
        "queries": os.path.join(DATA_SUBSAMPLED, "sk_helsinki", "slovak_helsinki_queries.dev.tsv"),
        "docs":    os.path.join(DATA_SUBSAMPLED, "sk_helsinki", "slovak_helsinki_collection.tsv"),
    },
    "nllb-1.3b": {
        "queries": os.path.join(DATA_SUBSAMPLED, "sk_nllb_1.3b", "slovak_nllb_1.3b_queries.dev.tsv"),
        "docs":    os.path.join(DATA_SUBSAMPLED, "sk_nllb_1.3b", "slovak_nllb_1.3b_collection.tsv"),
    },
    "nllb-3.3b": {
        "queries": os.path.join(DATA_SUBSAMPLED, "sk_nllb_3.3b", "slovak_nllb_3.3b_queries.dev.tsv"),
        "docs":    os.path.join(DATA_SUBSAMPLED, "sk_nllb_3.3b", "slovak_nllb_3.3b_collection.tsv"),
    },
    "madlad-7b": {
        "queries": os.path.join(DATA_SUBSAMPLED, "sk_madlad_7b", "slovak_madlad_7b_queries.dev.tsv"),
        "docs":    os.path.join(DATA_SUBSAMPLED, "sk_madlad_7b", "slovak_madlad_7b_collection.tsv"),
    },
}

EN_QUERIES = os.path.join(DATA_SUBSAMPLED, "en", "english_queries.dev.tsv")
EN_DOCS    = os.path.join(DATA_SUBSAMPLED, "en", "english_collection.tsv")


def load_tsv_lookup(path: str) -> dict[str, str]:
    """Return {id: text} for every line in a two-column TSV."""
    lookup: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) == 2:
                lookup[parts[0]] = parts[1]
    return lookup


def write_template(
    out_path: str,
    id_col: str,
    en_col: str,
    sk_tsv: str,
    en_lookup: dict[str, str],
    ref_ids: list[str],
) -> None:
    """Write one annotation CSV using a fixed ordered list of IDs.

    ref_ids guarantees the same rows appear in every model's template.
    The Slovak translation column is always named "translate_sk" to keep
    annotation blind with respect to the model that produced it.
    """
    sk_lookup = load_tsv_lookup(sk_tsv)
    missing_en = 0
    missing_sk = 0

    with open(out_path, "w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["order", id_col, en_col, "translate_sk", "da_score"])

        for i, item_id in enumerate(ref_ids, 1):
            en_text = en_lookup.get(item_id, "")
            sk_text = sk_lookup.get(item_id, "")
            if not en_text:
                missing_en += 1
            if not sk_text:
                missing_sk += 1
            writer.writerow([i, item_id, en_text, sk_text, ""])

    print(f"  Wrote {len(ref_ids)} rows → {os.path.relpath(out_path, ROOT)}", end="")
    if missing_en:
        print(f"  [!] {missing_en} rows had no English match", end="")
    if missing_sk:
        print(f"  [!] {missing_sk} rows had no Slovak match", end="")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate DA annotation templates for translation quality."
    )
    parser.add_argument("--n", type=int, default=100, help="Number of items per template (default: 100).")
    args = parser.parse_args()

    print("Loading English sources ...")
    en_queries = load_tsv_lookup(EN_QUERIES)
    en_docs    = load_tsv_lookup(EN_DOCS)
    print(f"  {len(en_queries):,} EN queries, {len(en_docs):,} EN docs loaded.")

    # Fix the reference IDs from the EN source so all models use the same rows.
    ref_query_ids = list(en_queries.keys())[:args.n]
    ref_doc_ids   = list(en_docs.keys())[:args.n]
    print(f"  Reference sample: {len(ref_query_ids)} queries, {len(ref_doc_ids)} docs.")

    os.makedirs(OUT_DIR, exist_ok=True)

    for system, cfg in SOURCES.items():
        print(f"\n[{system.upper()}]")
        write_template(
            out_path  = os.path.join(OUT_DIR, f"queries_{system}.csv"),
            id_col    = "query_id",
            en_col    = "query_en",
            sk_tsv    = cfg["queries"],
            en_lookup = en_queries,
            ref_ids   = ref_query_ids,
        )
        write_template(
            out_path  = os.path.join(OUT_DIR, f"docs_{system}.csv"),
            id_col    = "doc_id",
            en_col    = "doc_en",
            sk_tsv    = cfg["docs"],
            en_lookup = en_docs,
            ref_ids   = ref_doc_ids,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
