"""
Prepare annotation templates for translation quality evaluation.

Takes the first N queries (from the Slovak dev split) and the first N docs
(from the Slovak collection) for both Helsinki-NLP and NLLB-1.3B translations,
joins each with the corresponding English source text, and writes four CSVs
ready for human DA (Direct Assessment) annotation.

Output files (annotation/translation_quality/templates/):
    queries_helsinki.csv
    queries_nllb.csv
    docs_helsinki.csv
    docs_nllb.csv

Usage:
    python scripts/03_translation_quality.py [--n 50]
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
        "col_sk":  "translation_sk_helsinki",
    },
    "nllb-1.3b": {
        "queries": os.path.join(DATA_SUBSAMPLED, "sk_nllb_1.3b", "slovak_nllb_1.3b_queries.dev.tsv"),
        "docs":    os.path.join(DATA_SUBSAMPLED, "sk_nllb_1.3b", "slovak_nllb_1.3b_collection.tsv"),
        "col_sk":  "translation_sk_nllb-1.3b",
    },
}

EN_QUERIES = os.path.join(ROOT, "data", "raw", "en", "english_queries.dev.tsv")
EN_DOCS    = os.path.join(ROOT, "data", "raw", "en", "english_collection.tsv")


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
    sk_col: str,
    sk_tsv: str,
    en_lookup: dict[str, str],
    n: int,
) -> None:
    rows_written = 0
    missing_en = 0

    with open(sk_tsv, encoding="utf-8") as src, \
         open(out_path, "w", newline="", encoding="utf-8") as out:

        writer = csv.writer(out)
        writer.writerow(["order", id_col, en_col, sk_col, "da_score"])

        for line in src:
            if rows_written >= n:
                break
            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) != 2:
                continue
            item_id, sk_text = parts
            en_text = en_lookup.get(item_id, "")
            if not en_text:
                missing_en += 1
            writer.writerow([rows_written + 1, item_id, en_text, sk_text, ""])
            rows_written += 1

    print(f"  Wrote {rows_written} rows → {os.path.relpath(out_path, ROOT)}", end="")
    if missing_en:
        print(f"  [!] {missing_en} rows had no English match", end="")
    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate DA annotation templates for translation quality."
    )
    parser.add_argument("--n", type=int, default=50, help="Number of items per template (default: 50).")
    args = parser.parse_args()

    print(f"Loading English sources ...")
    en_queries = load_tsv_lookup(EN_QUERIES)
    en_docs    = load_tsv_lookup(EN_DOCS)
    print(f"  {len(en_queries):,} EN queries, {len(en_docs):,} EN docs loaded.")

    os.makedirs(OUT_DIR, exist_ok=True)

    for system, cfg in SOURCES.items():
        print(f"\n[{system.upper()}]")
        write_template(
            out_path  = os.path.join(OUT_DIR, f"queries_{system}.csv"),
            id_col    = "query_id",
            en_col    = "query_en",
            sk_col    = cfg["col_sk"],
            sk_tsv    = cfg["queries"],
            en_lookup = en_queries,
            n         = args.n,
        )
        write_template(
            out_path  = os.path.join(OUT_DIR, f"docs_{system}.csv"),
            id_col    = "doc_id",
            en_col    = "doc_en",
            sk_col    = cfg["col_sk"],
            sk_tsv    = cfg["docs"],
            en_lookup = en_docs,
            n         = args.n,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
