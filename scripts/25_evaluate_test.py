
"""
Final test-set evaluation: Baseline 1 vs. the keyword-pipeline's dev-set
winner vs. the pseudo-doc-pipeline's dev-set winner, with paired
significance testing (PROJECT_PIPELINE.md Sec 11, Sec 15.8). The keyword
pipeline is the one with the original keyword prompt; the promptv3 keyword
re-run (Sec 5.7) is compared on the dev set only and is not evaluated here.

Answers, for the very last time, all three research questions from Sec 1:
  - Sub-question 1 (technical): does the winning training objective beat
    Baseline 1 (no fine-tuning)? delta = winner - Baseline 1, per pipeline.
  - Sub-question 2 (linguistic): is that delta comparable across EN/DE/SK,
    or systematically smaller for lower-resource SK language?
  - Extension question: does the pseudo-doc-pipeline winner beat the
    keyword-pipeline winner, and does that differ by language (Sec 12,
    "Why keyword lists, not pseudo-documents?")?

CRITICAL -- test sets are touched EXACTLY ONCE (Sec 11.1). This script only
evaluates once per config/language it is asked to: there is no merge-on-load
like script 16's --configs (dev-set re-evaluation is safe because inference
is deterministic and re-running it is not a new decision point; touching the
test set at all is the one-time event this whole pipeline has been guarding
against since Sec 11.1). Consequently:
  - This script REFUSES to run without an explicit --confirm flag. Without
    it, it only prints what it WOULD do (resolved winners, output paths)
    and exits -- no test file is read, no model is loaded.
  - It REFUSES to run unless results/dev/ablation_results.json already
    contains the 9 dev-set configs it selects from (Baseline 1 + 4 keyword
    variants + 4 pseudo-doc variants) for all three languages -- i.e. both
    pipelines' dev-set ablations (script 16) must be complete first (Sec
    15.8, "script 25 runs after both pipelines' dev-set ablations are
    complete").
  - The two winners are RESOLVED PROGRAMMATICALLY from that dev-set file
    (same mean-nDCG@10-across-languages rule as script 16's
    select_best_variant), not hardcoded -- so this script cannot silently
    go stale if a future dev-set re-run changes which variant wins.

Metrics (Sec 11.2): MRR@10, nDCG@10, Recall@100, computed per language via
pytrec_eval, same as script 16. Per-query scores are kept (not just the mean) because
the paired significance test (Sec 11.4, scipy.stats.ttest_rel) needs matched
per-query pairs, not aggregates; script 16 only keeps means, since dev-set
variant selection only compares means.

The 3 configs give 3 pairs, compared per language (Sec 15.8): keyword winner
vs. Baseline 1, pseudo-doc winner vs. Baseline 1, and pseudo-doc winner vs.
keyword winner (the Extension question's delta). For every pair, the delta is
reported for all three metrics; the paired t-test is run on nDCG@10 only (the
metric the dev-set winners were selected by), at p < 0.05 per test, with no
multiple-comparison correction.

Input:
    results/dev/ablation_results.json                              (script 16, both pipelines complete)
    indexes/faiss_{lang}.index / _ids.json                          (script 14, keyword pipeline)
    indexes/faiss_baseline1_{lang}.index / _ids.json                (script 15, Baseline 1)
    indexes/faiss_pseudodoc_{lang}.index / _ids.json                (script 24, pseudo-doc pipeline)
    models/student_v*/ , models/student_pseudodoc_v*/               (scripts 12, 23)
    data/processed/test_{lang}.jsonl                                (script 13)

Output (written only when --confirm is passed; results/test/ is created if missing):
    results/test/final_results.json       -- aggregate_metrics {config: {lang: {metric: mean}}} for the
                                              3 configs, plus resolved winner names, deltas (every
                                              pair x language x metric) and the nDCG@10 significance
                                              section (every pair x language: t-stat, p-value, delta)
    results/test/per_query_scores.json    -- {config: {lang: {query_id: {metric: value}}}},
                                              the raw data the significance tests were computed from
    results/test/final_report.md          -- human-readable: summary table + a delta/significance
                                              section for each of the three pairs
    All are also printed to stdout as they are produced.

Usage:
    python scripts/25_evaluate_test.py                  # dry run: prints the plan, touches nothing
    python scripts/25_evaluate_test.py --confirm         # the real, once-only run
    CUDA_VISIBLE_DEVICES=0 python scripts/25_evaluate_test.py --confirm --batch-size 256

    All implemented arguments:
        --confirm      actually run and write results/test/ outputs (default: dry run only)
        --lang         en|de|sk   only evaluate this language, default: all three (should
                                   normally be left at the default for the real, reported run)
        --limit        N          only evaluate the first N test queries per language --
                                   smoke-testing the script's plumbing only, still requires --confirm
        --batch-size   N          query encoding batch size, default: 256
        --top-k        N          retrieval depth / Recall@k cutoff, default: 100
"""

import argparse
import datetime
import json
import os

import faiss
import numpy as np
import pytrec_eval
import torch
from scipy import stats
from sentence_transformers import SentenceTransformer

ROOT           = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR  = os.path.join(ROOT, "data", "processed")
INDEXES_DIR    = os.path.join(ROOT, "indexes")
MODELS_DIR     = os.path.join(ROOT, "models")
DEV_RESULTS_DIR  = os.path.join(ROOT, "results", "dev")
TEST_RESULTS_DIR = os.path.join(ROOT, "results", "test")
BASE_MODEL     = "Alibaba-NLP/gte-multilingual-base"

TEST_FILES = {
    "en": "test_en.jsonl",
    "de": "test_de.jsonl",
    "sk": "test_sk_madlad_7b.jsonl",
}
LANGUAGES = list(TEST_FILES)

# Mirrors script 16's CONFIGS (model path + index prefix per config name),
# minus its promptv3 configs, which are not part of the test-set comparison
# -- duplicated rather than imported, matching this codebase's existing
# pattern of standalone, numbered pipeline scripts (e.g. 10/21, 11/22, 12/23,
# 14/24 are each pairs of parallel, non-importing scripts).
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
}
KEYWORD_VARIANT_CONFIGS   = [name for name in CONFIGS if name.startswith("variant")]
PSEUDODOC_VARIANT_CONFIGS = [name for name in CONFIGS if name.startswith("pseudodoc_variant")]
# The paired t-test runs on this metric only -- the one the dev-set winners were selected by.
SIGNIFICANCE_METRIC = "nDCG@10"


def load_test_data(lang: str, limit: int | None = None) -> tuple[dict, dict]:
    """Return ({query_id: query_text}, {query_id: {passage_id: relevance}}) for a test file.

    qrels has exactly one relevant passage per query (mMARCO convention, same as script 16).
    """
    path = os.path.join(PROCESSED_DIR, TEST_FILES[lang])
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


def compute_metrics_per_query(results: dict, qrels: dict, k_mrr: int = 10, k_ndcg: int = 10,
                               k_recall: int = 100) -> dict:
    """Same MRR@10 / nDCG@10 / Recall@100 as script 16's compute_metrics -- scored by
    pytrec_eval, not hand-rolled formulas -- but returns the per-query breakdown instead of
    collapsing straight to the mean -- script 25 needs the per-query scores for the paired
    significance test (Sec 11.4); script 16 never did, since dev-set variant selection only
    ever compared means.

    results: {query_id: [(passage_id, score), ...]} sorted by score descending.
    qrels: {query_id: {passage_id: relevance_label}} where label >= 1 means relevant.
    Returns {query_id: {"MRR@10": .., "nDCG@10": .., f"Recall@{k_recall}": ..}}.
    """
    recall_key = f"Recall@{k_recall}"

    qrel = {qid: rels for qid, rels in
            ((qid, {pid: rel for pid, rel in rels.items() if rel >= 1}) for qid, rels in qrels.items())
            if rels}

    run_cutoff = {qid: dict(ranked[:k_recall]) for qid, ranked in results.items() if qid in qrel}
    run_mrr = {qid: dict(ranked[:k_mrr]) for qid, ranked in results.items() if qid in qrel}

    ndcg_key, recall_key_pte = f"ndcg_cut_{k_ndcg}", f"recall_{k_recall}"
    scores_cutoff = pytrec_eval.RelevanceEvaluator(qrel, {f"ndcg_cut.{k_ndcg}", f"recall.{k_recall}"}).evaluate(run_cutoff)
    scores_mrr = pytrec_eval.RelevanceEvaluator(qrel, {"recip_rank"}).evaluate(run_mrr)

    return {
        qid: {
            "MRR@10": scores_mrr[qid]["recip_rank"],
            "nDCG@10": scores_cutoff[qid][ndcg_key],
            recall_key: scores_cutoff[qid][recall_key_pte],
        }
        for qid in qrel
    }


def aggregate_metrics(per_query: dict) -> dict:
    """Mean over queries, per metric -- same numbers script 16 would have reported."""
    metric_names = next(iter(per_query.values())).keys()
    return {m: float(np.mean([v[m] for v in per_query.values()])) for m in metric_names}


def resolve_pipeline_winner(dev_results: dict, variant_configs: list, langs: list) -> str:
    """Same selection rule as script 16's select_best_variant: argmax of mean nDCG@10
    across languages. Re-implemented here (not imported -- script filenames starting with
    a digit aren't importable as plain modules) so script 25 always reflects whatever
    script 16 last decided, rather than a hardcoded variant name going stale."""
    means = {
        name: sum(dev_results[name][lang]["nDCG@10"] for lang in langs) / len(langs)
        for name in variant_configs
    }
    return max(means, key=lambda name: means[name])


def check_dev_ablation_complete(dev_results: dict, langs: list) -> None:
    """Refuse to proceed unless script 16 has already evaluated all 9 configs on all
    requested languages -- Sec 15.8: script 25 must run only after both pipelines'
    dev-set ablations are complete, since that is what resolves the two winners below."""
    required = list(CONFIGS)
    missing = [name for name in required if not all(lang in dev_results.get(name, {}) for lang in langs)]
    if missing:
        raise SystemExit(
            "results/dev/ablation_results.json is missing data for: " + ", ".join(missing) +
            f" (languages required: {', '.join(l.upper() for l in langs)}).\n"
            "Run scripts/16_evaluate_dev.py (with --configs to add whatever is missing) "
            "until both pipelines' dev-set ablations are complete, THEN run this script."
        )


def paired_significance(per_query_a: dict, per_query_b: dict, metric: str, alpha: float = 0.05) -> dict:
    """Paired t-test (Sec 11.4) between two configs' per-query scores on one metric,
    matched by query_id. delta is mean(b) - mean(a); b is passed first to ttest_rel so
    t has the same sign as delta (positive = b better)."""
    common_qids = sorted(set(per_query_a) & set(per_query_b))
    scores_a = [per_query_a[qid][metric] for qid in common_qids]
    scores_b = [per_query_b[qid][metric] for qid in common_qids]
    t_stat, p_value = stats.ttest_rel(scores_b, scores_a)
    t_stat, p_value = float(t_stat), float(p_value)
    mean_a = float(np.mean(scores_a))
    mean_b = float(np.mean(scores_b))
    return {
        "n_queries": len(common_qids),
        "mean_a": mean_a,
        "mean_b": mean_b,
        "delta_b_minus_a": mean_b - mean_a,
        "t_stat": t_stat,
        "p_value": p_value,
        "significant_at_0.05": bool(p_value < alpha),
    }


def build_summary_table(all_results: dict, config_order: list, langs: list, top_k: int) -> str:
    recall_key = f"Recall@{top_k}"
    lines = []
    for metric in ["MRR@10", "nDCG@10", recall_key]:
        lines.append(f"\n{metric}")
        header = "| Configuration".ljust(38) + "".join(f"| {lang.upper()}".ljust(10) for lang in langs) + "|"
        lines.append(header)
        lines.append("|" + "-" * (len(header) - 2) + "|")
        for config_name in config_order:
            row = f"| {config_name}".ljust(38)
            for lang in langs:
                row += f"| {all_results[config_name][lang][metric]:.4f}".ljust(10)
            lines.append(row + "|")
    return "\n".join(lines)


def build_pair_section(title: str, deltas_for_pair: dict, sig_for_pair: dict, langs: list,
                       recall_key: str) -> str:
    """deltas_for_pair: {lang: {metric: delta}}; sig_for_pair: {lang: paired_significance() dict}
    on SIGNIFICANCE_METRIC. Delta line uses the same format as script 16's head-to-head section."""
    lines = [f"\n{title}"]
    for lang in langs:
        d = deltas_for_pair[lang]
        s = sig_for_pair[lang]
        marker = "significant (p<0.05)" if s["significant_at_0.05"] else "not significant"
        lines.append(f"  {lang.upper()}: " + "  ".join(f"{m} {d[m]:+.4f}" for m in ["MRR@10", "nDCG@10", recall_key]))
        lines.append(f"      paired t-test on {SIGNIFICANCE_METRIC}: t={s['t_stat']:+.3f}  p={s['p_value']:.4g}  "
                     f"{marker}  (n={s['n_queries']})")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(
        description="Final test-set evaluation: Baseline 1 vs. keyword-pipeline winner vs. "
                     "pseudo-doc-pipeline winner, with paired significance testing. "
                     "Test sets are touched exactly once (Sec 11.1) -- requires --confirm to run for real.")
    parser.add_argument("--confirm", action="store_true",
                         help="Actually run the evaluation and write results/test/ outputs. "
                              "Without this flag, only prints the resolved plan and exits -- "
                              "no test file is read, no model is loaded, nothing is written.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None,
                         help="Only evaluate this language (default: all three -- should "
                              "normally be left at the default for the real, reported run).")
    parser.add_argument("--limit", type=int, default=None,
                         help="Only evaluate the first N test queries per language -- for "
                              "smoke-testing the script's plumbing only. NOTE: this still reads "
                              "real rows from the real test files and still requires --confirm; "
                              "prefer testing against script 16's dev files while developing "
                              "this script, and only point it at the real test set for the "
                              "one real, final run.")
    parser.add_argument("--batch-size", type=int, default=256, help="Query encoding batch size (default: 256).")
    parser.add_argument("--top-k", type=int, default=100, help="Retrieval depth / Recall@k cutoff (default: 100).")
    args = parser.parse_args()

    langs = [args.lang] if args.lang else LANGUAGES
    recall_key = f"Recall@{args.top_k}"

    dev_results_path = os.path.join(DEV_RESULTS_DIR, "ablation_results.json")
    if not os.path.exists(dev_results_path):
        raise SystemExit(f"{dev_results_path} not found -- run scripts/16_evaluate_dev.py first.")
    with open(dev_results_path, encoding="utf-8") as f:
        dev_results = json.load(f)

    check_dev_ablation_complete(dev_results, LANGUAGES)  # winners are always resolved on all 3 langs
    keyword_winner = resolve_pipeline_winner(dev_results, KEYWORD_VARIANT_CONFIGS, LANGUAGES)
    pseudodoc_winner = resolve_pipeline_winner(dev_results, PSEUDODOC_VARIANT_CONFIGS, LANGUAGES)

    config_order = ["baseline1_naive", keyword_winner, pseudodoc_winner]
    pairs = [
        ("baseline1_naive", keyword_winner,   "Sub-Q1 (keyword pipeline): keyword winner vs. Baseline 1"),
        ("baseline1_naive", pseudodoc_winner, "Sub-Q1 (pseudo-doc pipeline): pseudo-doc winner vs. Baseline 1"),
        (keyword_winner, pseudodoc_winner,    "Extension question: pseudo-doc winner vs. keyword winner"),
    ]

    print("Resolved from results/dev/ablation_results.json (mean nDCG@10 across EN/DE/SK):")
    print(f"  Keyword-pipeline winner:   {keyword_winner}")
    print(f"  Pseudo-doc-pipeline winner: {pseudodoc_winner}")
    print(f"\nWill evaluate on the TEST sets: {', '.join(config_order)}")
    print(f"Languages: {', '.join(l.upper() for l in langs)}" + (f"  (--limit {args.limit})" if args.limit else ""))
    print(f"Will write: {os.path.join(TEST_RESULTS_DIR, 'final_results.json')}")
    print(f"            {os.path.join(TEST_RESULTS_DIR, 'per_query_scores.json')}")
    print(f"            {os.path.join(TEST_RESULTS_DIR, 'final_report.md')}")

    if not args.confirm:
        print("\nDry run (no --confirm passed) -- nothing was read from the test set and "
              "nothing was written. Pass --confirm to actually run this. Remember: the test "
              "set is touched exactly once (Sec 11.1) -- only pass --confirm when you mean it.")
        return

    print("\n*** --confirm passed: evaluating on the TEST sets now. ***")
    os.makedirs(TEST_RESULTS_DIR, exist_ok=True)

    aggregate_results = {}
    per_query_results = {}
    for config_name in config_order:
        cfg = CONFIGS[config_name]
        print(f"\n=== {config_name} ===")
        print(f"Loading model: {cfg['model_path']}")
        model = SentenceTransformer(cfg["model_path"], trust_remote_code=True)
        model.eval()

        aggregate_results[config_name] = {}
        per_query_results[config_name] = {}
        for lang in langs:
            queries, qrels = load_test_data(lang, args.limit)
            index, id_map = load_index(cfg["index_prefix"], lang)
            ranked = retrieve(model, queries, index, id_map, args.batch_size, args.top_k)
            per_query = compute_metrics_per_query(ranked, qrels, k_recall=args.top_k)
            per_query_results[config_name][lang] = per_query
            metrics = aggregate_metrics(per_query)
            aggregate_results[config_name][lang] = metrics
            print(f"  [{lang.upper()}] {len(queries):,} queries -> "
                  f"MRR@10={metrics['MRR@10']:.4f}  nDCG@10={metrics['nDCG@10']:.4f}  "
                  f"{recall_key}={metrics[recall_key]:.4f}")

        del model
        torch.cuda.empty_cache()

    print(f"\nComputing deltas and paired t-tests on {SIGNIFICANCE_METRIC} (Sec 11.4)...")
    deltas = {}
    significance = {}
    pair_sections = []
    for config_a, config_b, title in pairs:
        pair_key = f"{config_a}__vs__{config_b}"
        deltas[pair_key] = {
            lang: {metric: aggregate_results[config_b][lang][metric] - aggregate_results[config_a][lang][metric]
                   for metric in ["MRR@10", "nDCG@10", recall_key]}
            for lang in langs
        }
        significance[pair_key] = {
            lang: paired_significance(per_query_results[config_a][lang],
                                      per_query_results[config_b][lang], SIGNIFICANCE_METRIC)
            for lang in langs
        }
        pair_sections.append(build_pair_section(title, deltas[pair_key], significance[pair_key], langs, recall_key))

    final_results = {
        "generated": datetime.datetime.now().isoformat(timespec="seconds"),
        "languages": langs,
        "top_k": args.top_k,
        "resolved_winners": {"keyword_pipeline": keyword_winner, "pseudodoc_pipeline": pseudodoc_winner},
        "aggregate_metrics": aggregate_results,
        "deltas": deltas,
        "significance_metric": SIGNIFICANCE_METRIC,
        "significance": significance,
    }
    if args.limit is not None:
        final_results["NOTE"] = f"--limit {args.limit} was set -- SMOKE TEST, not real results."

    results_path = os.path.join(TEST_RESULTS_DIR, "final_results.json")
    with open(results_path, "w", encoding="utf-8") as f:
        json.dump(final_results, f, indent=2)
    print(f"\nWrote {results_path}")

    per_query_path = os.path.join(TEST_RESULTS_DIR, "per_query_scores.json")
    with open(per_query_path, "w", encoding="utf-8") as f:
        json.dump(per_query_results, f, indent=2)
    print(f"Wrote {per_query_path}")

    header_lines = [
        "Final test-set evaluation report",
        f"Generated: {final_results['generated']}",
        f"Languages: {', '.join(l.upper() for l in langs)}",
        f"Top-k (retrieval depth / Recall@k): {args.top_k}",
        f"Keyword-pipeline winner (resolved from dev-set ablation): {keyword_winner}",
        f"Pseudo-doc-pipeline winner (resolved from dev-set ablation): {pseudodoc_winner}",
    ]
    if args.limit is not None:
        header_lines.append(f"NOTE: --limit {args.limit} was set -- SMOKE TEST, not real results.")
    report_sections = (
        ["\n".join(header_lines), build_summary_table(aggregate_results, config_order, langs, args.top_k)]
        + pair_sections
    )
    report_text = "\n".join(report_sections) + "\n"
    print(report_text)

    report_path = os.path.join(TEST_RESULTS_DIR, "final_report.md")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(report_text)
    print(f"Wrote {report_path}")


if __name__ == "__main__":
    main()
