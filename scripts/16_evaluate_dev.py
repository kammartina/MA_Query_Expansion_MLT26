
"""
Dev-set ablation: retrieval + IR metrics for the keyword pipeline's four
student variants (v1-prompt), the pseudo-doc pipeline's four student
variants, the promptv3 keyword-pipeline's four student variants, and
Baseline 1 (PROJECT_PIPELINE.md §8.3, §10, §11, §15.7).

Answers Sub-question 1 (technical, §1 "Research questions") for each
pipeline independently: which training objective is most effective? Each
variant's query encoder is run against its pipeline's shared FAISS index
(v1-prompt keyword variants -> script 14's default index; promptv3 keyword
variants -> script 14 --tag promptv3's index; pseudo-doc variants -> script
24's index, frozen pseudo-doc teacher passage encoder). Baseline 1's query
encoder (off-the-shelf, no fine-tuning) is run against its own separate
index (script 15, off-the-shelf passage encoder) -- these encoder families
all embed into different spaces, so they cannot share an index. All
configurations are evaluated on the same dev sets (script 13). Test sets
are NOT touched by this script.

Metrics (§11.2): MRR@10, nDCG@10, Recall@100, computed per language via
pytrec_eval (the standard trec_eval scoring tool's Python binding), not
hand-rolled formulas. qrels are built directly from each dev_{lang}.jsonl
row's positive_passage -- mMARCO dev has exactly one labelled-relevant
passage per query.

This script only performs variant SELECTION (which of the 4 variants is
best, per the dev sets) within each pipeline, plus a preview of the
head-to-head delta between the two pipelines' winners. Confirming the
winner(s) against Baseline 1 on the held-out test sets, and the paired
significance testing (§11.4), happens once in script 25 -- not here, to
keep the test sets untouched until the very end (§11.1).

Since evaluation is a frozen-weights forward pass (no training), re-running
a config that's already in ablation_results.json is deterministic and
reproduces the same numbers -- it does not "contaminate" the dev set the
way touching the test set would. --configs exists purely to skip redundant
compute, not because re-running would be unsafe: when adding new configs,
results are merged into the existing ablation_results.json (per config,
per language) rather than recomputing everything from scratch.

Input:
    indexes/faiss_{lang}.index / faiss_{lang}_ids.json                     (script 14, shared across the 4 keyword (v1-prompt) variants)
    indexes/faiss_baseline1_{lang}.index / _ids.json                        (script 15, Baseline 1 only)
    indexes/faiss_pseudodoc_{lang}.index / _ids.json                        (script 24, shared across the 4 pseudo-doc variants)
    indexes/faiss_promptv3_{lang}.index / _ids.json                        (script 14 --tag promptv3, shared across the 4 promptv3 variants)
    models/student_v1_dist_only/ .. student_v4_warmup/                      (script 12)
    models/student_pseudodoc_v1_dist_only/ .. student_pseudodoc_v4_warmup/  (script 23)
    models/student_promptv3_v1_dist_only/ .. student_promptv3_v4_warmup/    (script 12 --tag promptv3)
    data/processed/dev_{lang}.jsonl                                         (script 13)

Output:
    results/dev/ablation_results.json    -- {config: {lang: {metric: value}}}, machine-readable
    results/dev/ablation_report.md       -- human-readable: summary table + per-pipeline best-variant
                                             selection + head-to-head pipeline delta
    Both are also printed to stdout (per-config/per-language metrics as they
    run, then the summary tables and dev-set-selected best variants).

Usage:
    python scripts/16_evaluate_dev.py
    python scripts/16_evaluate_dev.py --configs pseudodoc_variant1_dist_only pseudodoc_variant2_cont_only pseudodoc_variant3_combined_fixed pseudodoc_variant4_warmup
    python scripts/16_evaluate_dev.py --configs promptv3_variant1_dist_only promptv3_variant2_cont_only promptv3_variant3_combined_fixed promptv3_variant4_warmup
    python scripts/16_evaluate_dev.py --lang en --limit 100   # smoke test
    CUDA_VISIBLE_DEVICES=0 python scripts/16_evaluate_dev.py --batch-size 256

    All implemented arguments:
        --lang        en|de|sk   only evaluate this language, default: all three
        --limit       N          only evaluate the first N dev queries per language -- smoke-testing only
        --batch-size  N          query encoding batch size, default: 256
        --top-k       N          retrieval depth / Recall@k cutoff, default: 100
        --configs     NAME ...   only run these configs (default: all); merges into the existing
                                  ablation_results.json rather than overwriting it
"""

import argparse
import datetime
import json
import os

import faiss
import numpy as np
import pytrec_eval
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
# four keyword-pipeline (v1-prompt) variants, then the four pseudo-doc-pipeline
# variants, then the four promptv3 variants, each in numeric order.
CONFIGS = {
    "baseline1_naive":         {"model_path": BASE_MODEL, "index_prefix": "faiss_baseline1"},
    "variant1_dist_only":      {"model_path": os.path.join(MODELS_DIR, "student_v1_dist_only"),      "index_prefix": "faiss"},
    "variant2_cont_only":      {"model_path": os.path.join(MODELS_DIR, "student_v2_cont_only"),      "index_prefix": "faiss"},
    "variant3_combined_fixed": {"model_path": os.path.join(MODELS_DIR, "student_v3_combined_fixed"), "index_prefix": "faiss"},
    "variant4_warmup":         {"model_path": os.path.join(MODELS_DIR, "student_v4_warmup"),         "index_prefix": "faiss"},
    "pseudodoc_variant1_dist_only":      {"model_path": os.path.join(MODELS_DIR, "student_pseudodoc_v1_dist_only"),      "index_prefix": "faiss_pseudodoc"},
    "pseudodoc_variant2_cont_only":      {"model_path": os.path.join(MODELS_DIR, "student_pseudodoc_v2_cont_only"),      "index_prefix": "faiss_pseudodoc"},
    "pseudodoc_variant3_combined_fixed": {"model_path": os.path.join(MODELS_DIR, "student_pseudodoc_v3_combined_fixed"), "index_prefix": "faiss_pseudodoc"},
    "pseudodoc_variant4_warmup":         {"model_path": os.path.join(MODELS_DIR, "student_pseudodoc_v4_warmup"),         "index_prefix": "faiss_pseudodoc"},
    "promptv3_variant1_dist_only":      {"model_path": os.path.join(MODELS_DIR, "student_promptv3_v1_dist_only"),      "index_prefix": "faiss_promptv3"},
    "promptv3_variant2_cont_only":      {"model_path": os.path.join(MODELS_DIR, "student_promptv3_v2_cont_only"),      "index_prefix": "faiss_promptv3"},
    "promptv3_variant3_combined_fixed": {"model_path": os.path.join(MODELS_DIR, "student_promptv3_v3_combined_fixed"), "index_prefix": "faiss_promptv3"},
    "promptv3_variant4_warmup":         {"model_path": os.path.join(MODELS_DIR, "student_promptv3_v4_warmup"),         "index_prefix": "faiss_promptv3"},
}
KEYWORD_VARIANT_CONFIGS   = [name for name in CONFIGS if name.startswith("variant")]
PSEUDODOC_VARIANT_CONFIGS = [name for name in CONFIGS if name.startswith("pseudodoc_variant")]
PROMPTV3_VARIANT_CONFIGS  = [name for name in CONFIGS if name.startswith("promptv3_variant")]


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

    Scored by pytrec_eval (the Python binding for trec_eval, the standard IR scoring
    tool) rather than by hand. trec_eval has no cutoff-parameterized reciprocal-rank
    measure, so MRR@k is obtained by truncating each query's ranking to its first k
    results before scoring with the uncut 'recip_rank' measure -- the same method the
    official MS MARCO eval script uses. nDCG@k and Recall@k use trec_eval's native
    cutoff measures directly.
    """
    qrel = {qid: rels for qid, rels in
            ((qid, {pid: rel for pid, rel in rels.items() if rel >= 1}) for qid, rels in qrels.items())
            if rels}

    run_cutoff = {qid: dict(ranked[:k_recall]) for qid, ranked in results.items() if qid in qrel}
    run_mrr = {qid: dict(ranked[:k_mrr]) for qid, ranked in results.items() if qid in qrel}

    ndcg_key, recall_key = f"ndcg_cut_{k_ndcg}", f"recall_{k_recall}"
    scores_cutoff = pytrec_eval.RelevanceEvaluator(qrel, {f"ndcg_cut.{k_ndcg}", f"recall.{k_recall}"}).evaluate(run_cutoff)
    scores_mrr = pytrec_eval.RelevanceEvaluator(qrel, {"recip_rank"}).evaluate(run_mrr)

    return {
        "MRR@10":  float(np.mean([s["recip_rank"] for s in scores_mrr.values()])),
        "nDCG@10": float(np.mean([s[ndcg_key] for s in scores_cutoff.values()])),
        f"Recall@{k_recall}": float(np.mean([s[recall_key] for s in scores_cutoff.values()])),
    }


def build_summary_table(all_results: dict, langs: list, top_k: int) -> str:
    """Rows are limited to configs that have data for every requested language --
    e.g. after a --configs run that only added some of a pipeline's 4 variants,
    the not-yet-run ones are simply omitted rather than crashing the report."""
    recall_key = f"Recall@{top_k}"
    ready_configs = [name for name in CONFIGS if all(lang in all_results.get(name, {}) for lang in langs)]
    skipped = [name for name in CONFIGS if name not in ready_configs]

    lines = []
    for metric in ["MRR@10", "nDCG@10", recall_key]:
        lines.append(f"\n{metric}")
        header = "| Configuration".ljust(38) + "".join(f"| {lang.upper()}".ljust(10) for lang in langs) + "|"
        lines.append(header)
        lines.append("|" + "-" * (len(header) - 2) + "|")
        for config_name in ready_configs:
            row = f"| {config_name}".ljust(38)
            for lang in langs:
                row += f"| {all_results[config_name][lang][metric]:.4f}".ljust(10)
            lines.append(row + "|")
    if skipped:
        lines.append(f"\n(Not yet evaluated for {', '.join(l.upper() for l in langs)}, omitted above: {', '.join(skipped)})")
    return "\n".join(lines)


def select_best_variant(all_results: dict, langs: list, variant_configs: list, title: str) -> tuple[str | None, str]:
    """Return (best_config_name, report_section) for one pipeline's 4 variants,
    selected by mean nDCG@10 across languages. best_config_name is None -- with
    an explanatory section -- if not all 4 variants have data for every requested
    language yet (e.g. mid-way through an incremental --configs run)."""
    ready = [name for name in variant_configs if all(lang in all_results.get(name, {}) for lang in langs)]
    if len(ready) < len(variant_configs):
        missing = [name for name in variant_configs if name not in ready]
        return None, f"\n{title}: skipped -- not yet evaluated for all languages: {', '.join(missing)}"

    means = {
        name: sum(all_results[name][lang]["nDCG@10"] for lang in langs) / len(langs)
        for name in variant_configs
    }
    best = max(means, key=lambda name: means[name])
    lines = [f"\n{title} (by mean nDCG@10 across languages):"]
    for name, mean in sorted(means.items(), key=lambda kv: -kv[1]):
        marker = "  <-- best" if name == best else ""
        lines.append(f"  {name:<34} mean nDCG@10 = {mean:.4f}{marker}")
    return best, "\n".join(lines)


def build_pipeline_delta_section(all_results: dict, langs: list, baseline_config: str, challenger_config: str,
                                  recall_key: str, baseline_label: str = "keyword", challenger_label: str = "pseudo-doc") -> str:
    """Head-to-head delta (challenger - baseline) between two dev-set winners,
    per language and metric. With the default labels, this is the preview of
    the Extension-question comparison (§15.8: keyword pipeline vs. pseudo-doc
    pipeline), finalised on the test sets in script 25. Also reused, with
    different labels, for the (pre-Extension-question) v1-prompt-vs-promptv3
    keyword-prompt comparison -- a methodological input decision (which
    keyword prompt to lock in), not itself part of the Extension question."""
    lines = [f"\nHead-to-head delta: {challenger_config} ({challenger_label}) - {baseline_config} ({baseline_label}), per language:"]
    for lang in langs:
        parts = []
        for metric in ["MRR@10", "nDCG@10", recall_key]:
            delta = all_results[challenger_config][lang][metric] - all_results[baseline_config][lang][metric]
            parts.append(f"{metric} {delta:+.4f}")
        lines.append(f"  {lang.upper()}: " + "  ".join(parts))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Dev-set ablation across Baseline 1, the 4 keyword-pipeline student variants, and the 4 pseudo-doc-pipeline student variants.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None, help="Only evaluate this language (default: all three).")
    parser.add_argument("--limit", type=int, default=None, help="Only evaluate the first N dev queries per language -- for smoke-testing, not real use.")
    parser.add_argument("--batch-size", type=int, default=256, help="Query encoding batch size (default: 256).")
    parser.add_argument("--top-k", type=int, default=100, help="Retrieval depth / Recall@k cutoff (default: 100).")
    parser.add_argument("--configs", nargs="+", choices=list(CONFIGS), default=None,
                         help="Only run these configs (default: all). Results are merged into the existing "
                              "ablation_results.json rather than overwriting it, so this skips recomputing "
                              "configs that were already evaluated -- e.g. re-running only the pseudo-doc "
                              "variants after the keyword pipeline was already evaluated.")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES
    configs_to_run = {name: CONFIGS[name] for name in (args.configs or CONFIGS)}
    os.makedirs(RESULTS_DIR, exist_ok=True)

    results_path = os.path.join(RESULTS_DIR, "ablation_results.json")
    all_results = {}
    if os.path.exists(results_path):
        with open(results_path, encoding="utf-8") as f:
            all_results = json.load(f)

    for config_name, cfg in configs_to_run.items():
        print(f"\n=== {config_name} ===")
        print(f"Loading model: {cfg['model_path']}")
        model = SentenceTransformer(cfg["model_path"], trust_remote_code=True)
        model.eval()

        all_results.setdefault(config_name, {})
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

    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nWrote {results_path}")

    recall_key = f"Recall@{args.top_k}"
    header_lines = [
        "Dev-set ablation report",
        f"Generated: {datetime.datetime.now().isoformat(timespec='seconds')}",
        f"Languages: {', '.join(l.upper() for l in langs)}",
        f"Top-k (retrieval depth / Recall@k): {args.top_k}",
    ]
    if args.limit is not None:
        header_lines.append(f"NOTE: --limit {args.limit} was set -- SMOKE TEST, not real results.")
    if args.configs is not None:
        header_lines.append(f"NOTE: --configs restricted this run to: {', '.join(args.configs)} "
                             "(other entries below are merged in from a previous run).")
    report_sections = ["\n".join(header_lines), build_summary_table(all_results, langs, args.top_k)]

    if len(langs) == len(LANGUAGES):
        keyword_best, keyword_section = select_best_variant(
            all_results, langs, KEYWORD_VARIANT_CONFIGS, "Keyword-pipeline (v1-prompt) variant selection")
        pseudodoc_best, pseudodoc_section = select_best_variant(
            all_results, langs, PSEUDODOC_VARIANT_CONFIGS, "Pseudo-doc-pipeline variant selection")
        promptv3_best, promptv3_section = select_best_variant(
            all_results, langs, PROMPTV3_VARIANT_CONFIGS, "Promptv3-pipeline variant selection")
        report_sections.append(keyword_section)
        report_sections.append(pseudodoc_section)
        report_sections.append(promptv3_section)
        if keyword_best is not None and pseudodoc_best is not None:
            report_sections.append(build_pipeline_delta_section(all_results, langs, keyword_best, pseudodoc_best, recall_key))
        else:
            report_sections.append("\n(Skipping keyword-vs-pseudodoc head-to-head delta -- both pipelines' best variants must be resolved first.)")
        if keyword_best is not None and promptv3_best is not None:
            report_sections.append(build_pipeline_delta_section(
                all_results, langs, keyword_best, promptv3_best, recall_key,
                baseline_label="v1-prompt keyword", challenger_label="promptv3 keyword"))
        else:
            report_sections.append("\n(Skipping v1-prompt-vs-promptv3 head-to-head delta -- both prompt pipelines' best variants must be resolved first.)")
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
