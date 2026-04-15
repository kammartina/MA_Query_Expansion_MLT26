"""
Shared data utilities for loading mMARCO TSV files and writing JSONL output.

Used by:
    scripts/02_prepare_dataset.py  — builds EN and DE JSONL files
    scripts/03_translate_slovak.py — builds SK JSONL files after translation
"""

import json
import os
from collections import defaultdict

from tqdm import tqdm

RAW_DIR   = os.path.join("data", "subsampled")
OUT_DIR   = os.path.join("data", "processed")
TRIPLES   = os.path.join("data", "subsampled", "triples.train.ids.small.tsv")
QRELS_DEV = os.path.join("data", "subsampled", "qrels.dev.tsv")


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------

def load_queries(path: str) -> dict[str, str]:
    """Load a queries TSV (query_id \\t query_text) into a {query_id: text} dict."""
    queries = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2:
                queries[parts[0]] = parts[1]
    return queries


def load_needed_passages(collection_path: str, needed_ids: set[str]) -> dict[str, str]:
    """Stream a collection TSV and return only passages whose IDs are in needed_ids.

    Stops early once every needed ID has been found, so large collections
    (8.8 M lines) are not read past the last required passage.
    """
    passages: dict[str, str] = {}
    remaining = set(needed_ids)
    with open(collection_path, encoding="utf-8") as f:
        for line in tqdm(f, desc=f"  Streaming {os.path.basename(collection_path)}", unit="lines"):
            if not remaining:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 2 and parts[0] in remaining:
                passages[parts[0]] = parts[1]
                remaining.discard(parts[0])
    if remaining:
        print(f"  Warning: {len(remaining):,} passage IDs not found in collection.")
    return passages


def read_triples(path: str, max_rows: int | None = None) -> tuple[list[tuple], set[str], set[str]]:
    """Read the triples TSV (query_id \\t pos_id \\t neg_id).

    Returns:
        triples:     list of (query_id, positive_passage_id, negative_passage_id)
        needed_qids: set of all query IDs referenced
        needed_pids: set of all passage IDs referenced (positives + negatives)
    """
    triples: list[tuple] = []
    needed_qids: set[str] = set()
    needed_pids: set[str] = set()

    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(tqdm(f, desc="Reading triples", unit="rows")):
            if max_rows is not None and i >= max_rows:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            qid, pos_id, neg_id = parts[0], parts[1], parts[2]
            triples.append((qid, pos_id, neg_id))
            needed_qids.add(qid)
            needed_pids.add(pos_id)
            needed_pids.add(neg_id)

    print(f"  {len(triples):,} triples | {len(needed_qids):,} unique queries "
          f"| {len(needed_pids):,} unique passages")
    return triples, needed_qids, needed_pids


def read_qrels(path: str) -> dict[str, list[str]]:
    """Read a qrels TSV (query_id  0  passage_id  relevance).

    Returns {query_id: [relevant_passage_id, ...]} for relevance >= 1.
    """
    qrels: dict[str, list[str]] = defaultdict(list)
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 4:
                continue
            qid, pid, rel = parts[0], parts[2], parts[3]
            if int(rel) >= 1:
                qrels[qid].append(pid)
    return dict(qrels)


# ---------------------------------------------------------------------------
# Writer
# ---------------------------------------------------------------------------

def write_jsonl(records, path: str) -> int:
    """Write an iterable of dicts to a JSONL file. Returns the number of records written."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    count = 0
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
    return count


# ---------------------------------------------------------------------------
# JSONL builders
# ---------------------------------------------------------------------------

def build_train_jsonl(
    lang_code: str,
    lang_name: str,
    triples: list[tuple],
    needed_pids: set[str],
) -> None:
    """Build train_{lang_code}.jsonl from triples + language TSV files.

    Each record contains a query, its positive passage, and one negative passage.
    """
    print(f"\n  [Train {lang_code.upper()}]")

    query_path      = os.path.join(RAW_DIR, lang_code, f"{lang_name}_queries.train.tsv")
    collection_path = os.path.join(RAW_DIR, lang_code, f"{lang_name}_collection.tsv")
    out_path        = os.path.join(OUT_DIR, f"train_{lang_code}.jsonl")

    queries  = load_queries(query_path)
    passages = load_needed_passages(collection_path, needed_pids)

    def records():
        skipped = 0
        for qid, pos_id, neg_id in triples:
            q   = queries.get(qid)
            pos = passages.get(pos_id)
            neg = passages.get(neg_id)
            if q is None or pos is None or neg is None:
                skipped += 1
                continue
            yield {
                "query_id":          qid,
                "query":             q,
                "language":          lang_code,
                "positive_passage":  {"id": pos_id, "text": pos},
                "negative_passages": [{"id": neg_id, "text": neg}],
            }
        if skipped:
            print(f"  Skipped {skipped:,} triples with missing query or passage text.")

    n = write_jsonl(tqdm(records(), desc="  Writing", unit="records"), out_path)
    print(f"  Wrote {n:,} records → {out_path}")


def build_dev_jsonl(
    lang_code: str,
    lang_name: str,
    qrels: dict[str, list[str]],
) -> None:
    """Build dev_{lang_code}.jsonl from qrels + language TSV files.

    Each record contains a query and its first available positive passage.
    negative_passages is empty — dev is used for evaluation only.
    """
    print(f"\n  [Dev {lang_code.upper()}]")

    query_path      = os.path.join(RAW_DIR, lang_code, f"{lang_name}_queries.dev.tsv")
    collection_path = os.path.join(RAW_DIR, lang_code, f"{lang_name}_collection.tsv")
    out_path        = os.path.join(OUT_DIR, f"dev_{lang_code}.jsonl")

    needed_pids = {pid for pids in qrels.values() for pid in pids}
    queries     = load_queries(query_path)
    passages    = load_needed_passages(collection_path, needed_pids)

    def records():
        for qid, pos_ids in qrels.items():
            q = queries.get(qid)
            pos_id, pos_text = None, None
            for pid in pos_ids:
                if pid in passages:
                    pos_id, pos_text = pid, passages[pid]
                    break
            if q is None or pos_text is None:
                continue
            yield {
                "query_id":          qid,
                "query":             q,
                "language":          lang_code,
                "positive_passage":  {"id": pos_id, "text": pos_text},
                "negative_passages": [],
            }

    n = write_jsonl(records(), out_path)
    print(f"  Wrote {n:,} records → {out_path}")
