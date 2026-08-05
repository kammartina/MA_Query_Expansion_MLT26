
"""
Dev-set ablation: retrieval + IR metrics for the four student variants and
Baseline 1 (PROJECT_PIPELINE.md §8.3, §10, §11).

Answers Sub-question 1 (technical, §1 "Research questions"): which training
objective is most effective? Each of the 4 variants' query encoders is run
against the shared FAISS index (script 14, frozen teacher passage encoder);
Baseline 1's query encoder (off-the-shelf, no fine-tuning) is run against
its own separate index (script 15, off-the-shelf passage encoder) -- the
two encoder families embed into different spaces, so they cannot share an
index. All five configurations are evaluated on the same dev sets (script
13). Test sets are NOT touched by this script.

Metrics (§11.2): MRR@10, nDCG@10, Recall@100, computed per language.
qrels are built directly from each dev_{lang}.jsonl row's positive_passage
-- mMARCO dev has exactly one labelled-relevant passage per query.

This script only performs variant SELECTION (which of the 4 variants is
best, per the dev sets). Confirming the winner against Baseline 1 on the
held-out test sets, and the paired significance testing (§11.4), happens
once in script 17 -- not here, to keep the test sets untouched until the
very end (§11.1).

Input:
    indexes/faiss_{lang}.index / faiss_{lang}_ids.json           (script 14, shared across the 4 variants)
    indexes/faiss_baseline1_{lang}.index / _ids.json              (script 15, Baseline 1 only)
    models/student_v1_dist_only/ .. student_v4_warmup/            (script 12)
    data/processed/dev_{lang}.jsonl                                (script 13)

Output:
    results/dev/ablation_results.json    -- {config: {lang: {metric: value}}}, machine-readable
    results/dev/ablation_report.md       -- human-readable: summary tables + best-variant selection
    Both are also printed to stdout (per-config/per-language metrics as they
    run, then the summary tables and dev-set-selected best variant).

Usage:
    python scripts/16_evaluate_dev.py
    python scripts/16_evaluate_dev.py --lang en --limit 100   # smoke test
    CUDA_VISIBLE_DEVICES=0 python scripts/16_evaluate_dev.py --batch-size 256
"""

import argparse
import datetime
import json
import math
import os

import faiss
import torch
from sentence_transformers import SentenceTransformer

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
INDEXES_DIR   = os.path.join(ROOT, "indexes")
MODELS_DIR    = os.path.join(ROOT, "models")
RESULTS_DIR   = os.path.join(ROOT, "results", "dev")
BASE_MODEL    = "Alibaba-NLP/gte-multilingual-base"

DEV_FILES = {
    "en": "dev_en.jsonl",
    "de": "dev_de.jsonl",
    "sk": "dev_sk_madlad_7b.jsonl",
}
LANGUAGES = list(DEV_FILES)

# Order matters for the printed summary table: Baseline 1 first, then the
# four variants in numeric order.
CONFIGS = {
    "baseline1_naive":         {"model_path": BASE_MODEL, "index_prefix": "faiss_baseline1"},
    "variant1_dist_only":      {"model_path": os.path.join(MODELS_DIR, "student_v1_dist_only"),      "index_prefix": "faiss"},
    "variant2_cont_only":      {"model_path": os.path.join(MODELS_DIR, "student_v2_cont_only"),      "index_prefix": "faiss"},
    "variant3_combined_fixed": {"model_path": os.path.join(MODELS_DIR, "student_v3_combined_fixed"), "index_prefix": "faiss"},
    "variant4_warmup":         {"model_path": os.path.join(MODELS_DIR, "student_v4_warmup"),         "index_prefix": "faiss"},
}
VARIANT_CONFIGS = [name for name in CONFIGS if name != "baseline1_naive"]


def load_dev_data(lang: str, limit: int | None = None) -> tuple[dict, dict]:
    """Return ({query_id: query_text}, {query_id: {passage_id: relevance}}) for a dev file.

    qrels has exactly one relevant passage per query (mMARCO dev convention).
    """
    path = os.path.join(PROCESSED_DIR, DEV_FILES[lang])
    queries, qrels = {}, {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if limit is not None and i >= limit:
                break
            row = json.loads(line)
            qid = row["query_id"]
            queries[qid] = row["query"]
            qrels[qid] = {row["positive_passage"]["id"]: 1}
    return queries, qrels


def load_index(prefix: str, lang: str) -> tuple[faiss.Index, list]:
    index_path = os.path.join(INDEXES_DIR, f"{prefix}_{lang}.index")
    ids_path = os.path.join(INDEXES_DIR, f"{prefix}_{lang}_ids.json")
    index = faiss.read_index(index_path)
    with open(ids_path, encoding="utf-8") as f:
        id_map = json.load(f)
    return index, id_map


def retrieve(model: SentenceTransformer, queries: dict, index: faiss.Index, id_map: list,
             batch_size: int, top_k: int) -> dict:
    """Encode all queries and search the index. Returns {query_id: [(passage_id, score), ...]}."""
    qids = list(queries.keys())
    texts = [queries[qid] for qid in qids]

    with torch.no_grad():
        query_embs = model.encode(
            texts,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")

    scores, indices = index.search(query_embs, top_k)  # type: ignore

    results = {}
    for row, qid in enumerate(qids):
        results[qid] = [
            (id_map[idx], float(scores[row][j]))
            for j, idx in enumerate(indices[row])
            if idx != -1
        ]
    return results


def compute_metrics(results: dict, qrels: dict, k_mrr: int = 10, k_ndcg: int = 10, k_recall: int = 100) -> dict:
    """results: {query_id: [(passage_id, score), ...]} sorted by score descending.
    qrels: {query_id: {passage_id: relevance_label}} where label >= 1 means relevant.
    """
    mrr_scores, ndcg_scores, recall_scores = [], [], []

    for qid, ranked_list in results.items():
        relevant = set(pid for pid, rel in qrels.get(qid, {}).items() if rel >= 1)
        if not relevant:
            continue

        mrr = 0.0
        for rank, (pid, _) in enumerate(ranked_list[:k_mrr], start=1):
            if pid in relevant:
                mrr = 1.0 / rank
                break
        mrr_scores.append(mrr)

        dcg = sum(1.0 / math.log2(rank + 1)
                  for rank, (pid, _) in enumerate(ranked_list[:k_ndcg], start=1)
                  if pid in relevant)
        ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, min(len(relevant), k_ndcg) + 1))
        ndcg_scores.append(dcg / ideal_dcg if ideal_dcg > 0 else 0.0)

        retrieved = set(pid for pid, _ in ranked_list[:k_recall])
        recall_scores.append(len(relevant & retrieved) / len(relevant))

    return {
        "MRR@10":            sum(mrr_scores) / len(mrr_scores),
        "nDCG@10":           sum(ndcg_scores) / len(ndcg_scores),
        f"Recall@{k_recall}": sum(recall_scores) / len(recall_scores),
    }


def build_summary_table(all_results: dict, langs: list, top_k: int) -> str:
    recall_key = f"Recall@{top_k}"
    lines = []
    for metric in ["MRR@10", "nDCG@10", recall_key]:
        lines.append(f"\n{metric}")
        header = "| Configuration".ljust(28) + "".join(f"| {lang.upper()}".ljust(10) for lang in langs) + "|"
        lines.append(header)
        lines.append("|" + "-" * (len(header) - 2) + "|")
        for config_name in CONFIGS:
            row = f"| {config_name}".ljust(28)
            for lang in langs:
                row += f"| {all_results[config_name][lang][metric]:.4f}".ljust(10)
            lines.append(row + "|")
    return "\n".join(lines)


def build_best_variant_section(all_results: dict, langs: list) -> str:
    means = {
        name: sum(all_results[name][lang]["nDCG@10"] for lang in langs) / len(langs)
        for name in VARIANT_CONFIGS
    }
    best = max(means, key=lambda name: means[name])
    lines = ["\nDev-set variant selection (by mean nDCG@10 across languages):"]
    for name, mean in sorted(means.items(), key=lambda kv: -kv[1]):
        marker = "  <-- best" if name == best else ""
        lines.append(f"  {name:<26} mean nDCG@10 = {mean:.4f}{marker}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Dev-set ablation across Baseline 1 and the 4 student variants.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None, help="Only evaluate this language (default: all three).")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N dev queries per language -- for smoke-testing, not real use.")
    parser.add_argument("--batch-size", type=int, default=256, help="Query encoding batch size (default: 256).")
    parser.add_argument("--top-k", type=int, default=100, help="Retrieval depth / Recall@k cutoff (default: 100).")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}
    for config_name, cfg in CONFIGS.items():
        print(f"\n=== {config_name} ===")
        print(f"Loading model: {cfg['model_path']}")
        model = SentenceTransformer(cfg["model_path"], trust_remote_code=True)
        model.eval()

        all_results[config_name] = {}
        for lang in langs:
            queries, qrels = load_dev_data(lang, args.limit)
            index, id_map = load_index(cfg["index_prefix"], lang)
            ranked = retrieve(model, queries, index, id_map, args.batch_size, args.top_k)
            metrics = compute_metrics(ranked, qrels, k_recall=args.top_k)
            all_results[config_name][lang] = metrics
            print(f"  [{lang.upper()}] {len(queries):,} queries -> "
                  f"MRR@10={metrics['MRR@10']:.4f}  nDCG@10={metrics['nDCG@10']:.4f}  "
                  f"Recall@{args.top_k}={metrics[f'Recall@{args.top_k}']:.4f}")

        del model
        torch.cuda.empty_cache()

    results_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {results_path}")

    header_lines = [
        "Dev-set ablation report",
        f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"Languages: {', '.join(l.upper() for l in langs)}",
        f"Top-k (retrieval depth / Recall@k): {args.top_k}",
    ]
    if args.limit is not None:
        header_lines.append(f"NOTE: --limit {args.limit} was set -- SMOKE TEST, not real results.")
    report_sections = ["\n".join(header_lines), build_summary_table(all_results, langs, args.top_k)]

    if len(langs) == len(LANGUAGES):
        report_sections.append(build_best_variant_section(all_results, langs))
    else:
        report_sections.append("\n(Skipping best-variant selection -- run all three languages for a real selection.)")

    report_text = "\n".join(report_sections) + "\n"
    print(report_text)

    report_path = os.path.join(RESULTS_DIR, "ablation_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
