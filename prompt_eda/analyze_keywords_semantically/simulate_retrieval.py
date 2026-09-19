"""
Retrieval simulation to choose a keyword prompt version before committing to a
full pipeline run (script 06 --prompt-version).

Rather than scoring keywords by a proxy, this measures whether they help find
the right passage -- searched against the REAL, FULL passage collection
(indexes/faiss_baseline1_{lang}.index, 201,642 passages/language, script 15),
not a small synthetic pool. An earlier version of this script built its own
~900-passage pool from the 100 sample queries' own triples; the plain query
alone already scored ~0.97-0.995 MRR@10 against that pool, a ceiling that left
no room for any prompt version to show a difference. Searching the same index
your real dev-set evaluation (script 16) uses reproduces that evaluation's
actual difficulty -- there, the same off-the-shelf model scores ~0.5-0.6
nDCG@10 (see results/dev/ablation_results.json, config baseline1_naive).

For each of the first --limit training queries, builds the enriched query
exactly as script 09 does, searches Baseline 1's index, and scores with the
same metrics script 16 uses. Four configurations are compared per language:
the plain query with no keywords (the reference), then prompt v1, v2 and v3.

No training is involved -- the off-the-shelf base encoder is used for both
queries and passages (matching Baseline 1's encoder exactly, since this reuses
its index), so this measures what enrichment does to retrieval before any
distillation, not the quality of a trained student. It is a screening tool for
prompt selection, not a substitute for the dev-set ablation (script 16), which
runs on the held-out dev queries with the fine-tuned student encoders.

IMPORTANT -- this metric rewards answer leakage. A keyword list containing the
answer makes the gold passage trivially easy to find, so a leaky prompt scores
well here. The score says which prompt helps retrieval, not whether that help is
legitimate; the leakage question needs separate (human) judgement.

What was copied from the pipeline for this simulation:
  - SEP_TOKEN and the enriched-query format: scripts/09_build_enriched_dataset.py:56,85
    KEEP IN SYNC -- if script 09's format changes, this simulation silently starts
    testing an input the pipeline never produces.
  - Encoder id, encode() settings, load_index(), compute_metrics():
    scripts/16_evaluate_dev.py (BASE_MODEL, retrieve(), pytrec_eval-based compute_metrics())

Input:
    indexes/faiss_baseline1_{lang}.index / _ids.json              (script 15, full 201,642-passage collection)
    data/processed/train_{lang}.jsonl                              (script 02/03, for query text + gold passage id)
    data/keywords/keywords_{lang}_{model}.jsonl                    (script 06, prompt v1)
    data/keywords/keywords_{lang}_{model}_promptv{2,3}.jsonl       (script 06, prompt v2/v3)

Output (written next to this script):
    prompt_eda/analyze_keywords_semantically/simulated_retrieval.csv   -- one row per language/config/metric
    prompt_eda/analyze_keywords_semantically/simulated_retrieval.png   -- MRR@10 and nDCG@10 per language and config
    Summary table is printed to stdout.

Usage:
    python prompt_eda/analyze_keywords_semantically/simulate_retrieval.py 2>&1 | tee logs/simulate_retrieval.log

    All implemented arguments:
        --langs       en de sk   languages to simulate, default: all three
        --limit       N          queries per language, default: 100 (the smoke-test window)
        --model       NAME       keyword-generation model, default: eurollm-9b-instruct-2512
        --batch-size  N          encoding batch size, default: 128
        --top-k       N          retrieval depth passed to FAISS search, default: 100
"""

import argparse
import json
import os

import faiss
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytrec_eval
import seaborn as sns
import torch
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))   # prompt_eda/<subfolder>/ -> repo root
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
KEYWORDS_DIR = os.path.join(ROOT, "data", "keywords")
INDEXES_DIR = os.path.join(ROOT, "indexes")
OUT_DIR = SCRIPT_DIR

BASE_MODEL = os.path.join(ROOT, "models", "teacher")   # the only encoder trained on query+keywords input at all (script 10)
SEP_TOKEN = "</s>"                                  # scripts/09_build_enriched_dataset.py:56

TRAIN_FILES = {
    "en": "train_en.jsonl",
    "de": "train_de.jsonl",
    "sk": "train_sk_madlad_7b.jsonl",
}

CONFIGS = ["plain", "v1", "v2", "v3"]
# "plain" is the reference, so it is greyed out; the three prompt versions take
# categorical slots 1-3 of the validated palette.
CONFIG_COLOURS = {"plain": "#898781", "v1": "#2a78d6", "v2": "#eb6834", "v3": "#1baf7a"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"

METRICS = ["MRR@10", "nDCG@10"]


def keyword_path(lang: str, model: str, version: str) -> str:
    suffix = "" if version == "v1" else f"_prompt{version}"
    return os.path.join(KEYWORDS_DIR, f"keywords_{lang}_{model}{suffix}.jsonl")


def load_window(lang: str, limit: int) -> tuple[dict, dict]:
    """Read the first `limit` training rows. Returns (queries, qrels); qrels'
    gold passage id is looked up in the FULL index below, not a local pool."""
    path = os.path.join(PROCESSED_DIR, TRAIN_FILES[lang])
    queries, qrels = {}, {}
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            row = json.loads(line)
            qid = row["query_id"]
            queries[qid] = row["query"]
            qrels[qid] = {row["positive_passage"]["id"]: 1}
    return queries, qrels


def load_index(lang: str) -> tuple["faiss.Index", list]:
    """scripts/16_evaluate_dev.py load_index(), pointed at Baseline 1's index
    (script 15) -- the real, full 201,642-passage collection, off-the-shelf
    encoder, matching this script's own query encoder."""
    index_path = os.path.join(INDEXES_DIR, f"faiss_{lang}.index")
    ids_path = os.path.join(INDEXES_DIR, f"faiss_{lang}_ids.json")
    index = faiss.read_index(index_path)
    with open(ids_path, encoding="utf-8") as f:
        id_map = json.load(f)
    return index, id_map


def load_keywords(lang: str, model: str, version: str) -> dict[str, list[str]]:
    out = {}
    with open(keyword_path(lang, model, version), encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            out[row["query_id"]] = row["keywords"]
    return out


def build_enriched_query(query: str, keywords: list[str]) -> str:
    """scripts/09_build_enriched_dataset.py:85. The trimming branch for the 8192-token
    limit is omitted -- a ten-keyword list cannot approach it."""
    return f"{query} {SEP_TOKEN} {', '.join(keywords)}"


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


def compute_metrics(results: dict, qrels: dict, k_mrr: int = 10, k_ndcg: int = 10) -> dict:
    """scripts/16_evaluate_dev.py. trec_eval has no cutoff-parameterized reciprocal-rank
    measure, so MRR@k truncates the ranking to k before scoring with 'recip_rank'."""
    qrel = {qid: rels for qid, rels in
            ((qid, {pid: rel for pid, rel in r.items() if rel >= 1}) for qid, r in qrels.items())
            if rels}
    run_ndcg = {qid: dict(ranked) for qid, ranked in results.items() if qid in qrel}
    run_mrr = {qid: dict(ranked[:k_mrr]) for qid, ranked in results.items() if qid in qrel}

    ndcg_key = f"ndcg_cut_{k_ndcg}"
    scores_ndcg = pytrec_eval.RelevanceEvaluator(qrel, {f"ndcg_cut.{k_ndcg}"}).evaluate(run_ndcg)
    scores_mrr = pytrec_eval.RelevanceEvaluator(qrel, {"recip_rank"}).evaluate(run_mrr)
    return {
        "MRR@10": float(np.mean([s["recip_rank"] for s in scores_mrr.values()])),
        "nDCG@10": float(np.mean([s[ndcg_key] for s in scores_ndcg.values()])),
    }


def rank(query_embs: np.ndarray, qids: list[str], index: "faiss.Index",
         id_map: list, top_k: int) -> dict:
    """scripts/16_evaluate_dev.py retrieve() -- FAISS search over the full index,
    in place of the earlier version's exact matmul over a small local pool."""
    scores, indices = index.search(query_embs, top_k)  # type: ignore
    results = {}
    for row, qid in enumerate(qids):
        results[qid] = [
            (id_map[idx], float(scores[row][j]))
            for j, idx in enumerate(indices[row])
            if idx != -1
        ]
    return results


def simulate_language(model: SentenceTransformer, lang: str, kw_model: str,
                      limit: int, batch_size: int, top_k: int) -> list[dict]:
    queries, qrels = load_window(lang, limit)
    index, id_map = load_index(lang)
    print(f"[{lang.upper()}] {len(queries)} queries against the full "
          f"{index.ntotal:,}-passage Baseline 1 index")
    qids = list(queries)

    records = []
    for config in CONFIGS:
        if config == "plain":
            texts = [queries[qid] for qid in qids]
        else:
            keywords = load_keywords(lang, kw_model, config)
            texts = [build_enriched_query(queries[qid], keywords[qid]) for qid in qids]

        ranked = rank(encode(model, texts, batch_size), qids, index, id_map, top_k)
        metrics = compute_metrics(ranked, qrels)
        print(f"  {config:<6} " + "  ".join(f"{m}={metrics[m]:.4f}" for m in METRICS))
        records.extend(
            {"language": lang.upper(), "config": config, "metric": m, "score": metrics[m]}
            for m in METRICS
        )
    return records


def plot(df: pd.DataFrame, out_path: str) -> None:
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "grid.color": GRID, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "font.family": "sans-serif", "axes.grid.axis": "y",
    })
    langs = sorted(df["language"].unique())
    fig, axes = plt.subplots(1, len(METRICS), figsize=(6.2 * len(METRICS), 5.0), sharey=False)

    for ax, metric in zip(np.atleast_1d(axes), METRICS):
        sub = df[df["metric"] == metric]
        sns.barplot(data=sub, x="language", y="score", hue="config", order=langs,
                    hue_order=CONFIGS, palette=CONFIG_COLOURS, width=0.75, ax=ax)
        for container in ax.containers:
            ax.bar_label(container, fmt="%.3f", fontsize=7.5, color="#52514e", padding=2)
        ax.set_title(metric, loc="left", fontsize=13, color=INK, pad=10)
        ax.set_xlabel("")
        ax.set_ylabel("score  (higher is better)", fontsize=9, color="#52514e")
        ax.legend_.remove()

    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=4, frameon=False,
               bbox_to_anchor=(0.99, 1.0), fontsize=10)
    fig.suptitle("Does keyword enrichment help retrieval? Off-the-shelf encoder, smoke-test window",
                 x=0.011, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    print(f"\nWrote {out_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Search Baseline 1's full FAISS index with plain vs keyword-enriched "
                    "queries, to screen prompt versions before a full pipeline run.")
    parser.add_argument("--langs", nargs="+", default=list(TRAIN_FILES), choices=list(TRAIN_FILES))
    parser.add_argument("--limit", type=int, default=100, help="Queries per language (default: 100).")
    parser.add_argument("--model", default="eurollm-9b-instruct-2512", help="Keyword-generation model.")
    parser.add_argument("--batch-size", type=int, default=128, help="Encoding batch size (default: 128).")
    parser.add_argument("--top-k", type=int, default=100, help="FAISS retrieval depth (default: 100).")
    args = parser.parse_args()

    print(f"Loading encoder: {BASE_MODEL}")
    encoder = SentenceTransformer(BASE_MODEL, trust_remote_code=True)   # scripts/16_evaluate_dev.py:284
    encoder.eval()

    records = []
    for lang in args.langs:
        records.extend(simulate_language(encoder, lang, args.model, args.limit, args.batch_size, args.top_k))

    df = pd.DataFrame(records)
    wide = df.pivot_table(index=["language", "config"], columns="metric", values="score").reset_index()
    wide["config"] = pd.Categorical(wide["config"], CONFIGS, ordered=True)
    wide = wide.sort_values(["language", "config"])

    print("\n" + "=" * 62)
    print(wide.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 62)
    print("\nNOTE: a prompt that leaks the answer into its keywords scores well here "
          "by construction. This ranks prompts by retrieval help, not by legitimacy.")

    csv_path = os.path.join(OUT_DIR, "simulated_retrieval.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")
    plot(df, os.path.join(OUT_DIR, "simulated_retrieval.png"))


if __name__ == "__main__":
    main()
