"""
Keyword quality annotation analysis.

Reads completed annotation CSVs from annotation/keyword_quality/completed/,
computes mean scores per model across three quality dimensions, measures
inter-annotator agreement (Krippendorff's α) among the human panel, and
tests statistical significance between every pair of models using the
Wilcoxon signed-rank test (appropriate for Likert-scale data).

Models are discovered per language from the completed files present, rather
than hardcoded, since the candidate models differ across languages (e.g.
Slovak has an extra SK-tuned variant).

When more than one language is analysed, Section 6 additionally pools items
across languages (paired by query_id, since EN/DE/SK query_ids are the same
underlying queries in translation) to rank and significance-test models for
the "one model for every language" case. Models not present in every
analysed language (e.g. the SK-only tuned variant) are excluded from it.

Rater roles:
    HUMAN_ANNOTATORS = annotator1, annotator2
        The human panel. All primary statistics (mean scores, composite
        scores, model-vs-model significance, IAA) are computed from these
        two only.
    llm_judge
        A transparently-labeled LLM judge added as a third, separate rater
        (see Section 5). Never pooled into the human Krippendorff's α or
        the primary model comparison — mixing a differently-behaved rater
        into "inter-annotator" agreement would misrepresent human-rater
        reliability. Instead it is validated against the human mean.

Expected input files (any subset present is handled gracefully):
    annotator{1,2}_{en,de,sk}_{model}.csv
    llm_judge_{en,de,sk}_{model}.csv

Each file must have columns:
    query_id, semantic_relevance, expansion_quality, linguistic_appropriateness

Output (annotation/keyword_quality/results/):
    keyword_quality_report.txt      full text report

Usage:
    python scripts/08_keyword_quality_analysis.py
    python scripts/08_keyword_quality_analysis.py --lang en   # one language only
"""

import argparse
import glob
import os
import re
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

ROOT             = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPLETED        = os.path.join(ROOT, "annotation", "keyword_quality", "completed")
RESULTS          = os.path.join(ROOT, "annotation", "keyword_quality", "results")
HUMAN_ANNOTATORS = ["annotator1", "annotator2"]
LLM_JUDGE        = "llm_judge"
ALL_RATERS       = HUMAN_ANNOTATORS + [LLM_JUDGE]
LANGUAGES        = ["en", "de", "sk"]
DIMENSIONS = [
    "semantic_relevance",
    "expansion_quality",
    "linguistic_appropriateness",
]

RATER_RE = re.compile(r"^(?:annotator\d+|llm_judge)_(.+)$")


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

_log_lines: list[str] = []


def tprint(*args) -> None:
    """Print to stdout and accumulate for the text report."""
    line = " ".join(str(a) for a in args)
    print(line)
    _log_lines.append(line)


def save_text_report(path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(_log_lines) + "\n")


# ---------------------------------------------------------------------------
# Discovery
# ---------------------------------------------------------------------------

def discover_models(languages: list[str]) -> dict[str, list[str]]:
    """Find all model names with completed annotation files, per language."""
    models_by_lang: dict[str, list[str]] = {}
    for lang in languages:
        pattern = os.path.join(COMPLETED, f"*_{lang}_*.csv")
        models = set()
        for path in glob.glob(pattern):
            fname = os.path.basename(path)[:-len(".csv")]
            m = RATER_RE.match(fname)
            if not m:
                continue
            rest = m.group(1)
            prefix = f"{lang}_"
            if rest.startswith(prefix):
                models.add(rest[len(prefix):])
        models_by_lang[lang] = sorted(models)
    return models_by_lang


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_completed(
    languages: list[str], models_by_lang: dict[str, list[str]]
) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Return {(rater, lang, model): DataFrame} for every file found."""
    data = {}
    for rater in ALL_RATERS:
        for lang in languages:
            for model in models_by_lang[lang]:
                fname = f"{rater}_{lang}_{model}.csv"
                path = os.path.join(COMPLETED, fname)
                if not os.path.exists(path):
                    continue
                df = pd.read_csv(path)
                missing = [c for c in ["query_id"] + DIMENSIONS if c not in df.columns]
                if missing:
                    tprint(f"  [!] Skipping {fname}: missing columns {missing}.")
                    continue
                df = df[["query_id"] + DIMENSIONS].copy()
                for dim in DIMENSIONS:
                    df[dim] = pd.to_numeric(df[dim], errors="coerce")
                df = df.dropna(subset=DIMENSIONS, how="all")
                if df.empty:
                    tprint(f"  [!] Skipping {fname}: no valid scores found.")
                    continue
                data[(rater, lang, model)] = df.set_index("query_id")
    return data


# ---------------------------------------------------------------------------
# Aggregation: mean scores per item across the human panel
# ---------------------------------------------------------------------------

def aggregate_scores(
    data: dict, lang: str, model: str, raters: list[str] = HUMAN_ANNOTATORS
) -> pd.DataFrame | None:
    """Average each dimension across the given raters for one lang × model cell."""
    frames = []
    for rater in raters:
        key = (rater, lang, model)
        if key in data:
            frames.append(data[key])
    if not frames:
        return None
    combined = pd.concat(frames).groupby("query_id")[DIMENSIONS].mean()
    return combined


# ---------------------------------------------------------------------------
# Krippendorff's alpha (interval metric)
# ---------------------------------------------------------------------------

def krippendorff_alpha_interval(ratings: np.ndarray) -> float:
    """
    Krippendorff's alpha for interval data.

    ratings: 2-D array (n_annotators × n_items), np.nan for missing.

    Only values from pairable items (>=2 raters) count, for Do AND De alike —
    a single-rater item carries no agreement information and must not leak
    into the expected-disagreement pool. Verified against the reference
    `krippendorff` package for the 2-rater case this module always calls
    with (compute_iaa uses exactly HUMAN_ANNOTATORS); it does not generalise
    to 3+ raters with uneven coverage, which never occurs here.
    """
    o_num, o_den = 0.0, 0.0
    pairable_vals: list[float] = []
    n_items = ratings.shape[1]
    for i in range(n_items):
        col = ratings[:, i]
        valid = col[~np.isnan(col)]
        m = len(valid)
        if m < 2:
            continue
        for a, b in combinations(valid, 2):
            o_num += (a - b) ** 2
        o_den += m * (m - 1) / 2
        pairable_vals.extend(valid.tolist())
    if o_den == 0:
        return float("nan")
    Do = o_num / o_den

    all_vals = np.array(pairable_vals)
    n = len(all_vals)
    if n < 2:
        return float("nan")
    De = sum(
        (all_vals[i] - all_vals[j]) ** 2
        for i in range(n) for j in range(i + 1, n)
    ) / (n * (n - 1) / 2)
    if De == 0:
        return float("nan")
    return 1.0 - Do / De


def compute_iaa(
    data: dict, lang: str, model: str, dim: str, raters: list[str] = HUMAN_ANNOTATORS
) -> dict:
    """Pearson r (all pairs) + Krippendorff's α for one lang × model × dimension."""
    series: dict[str, pd.Series] = {}
    for rater in raters:
        key = (rater, lang, model)
        if key not in data or dim not in data[key].columns:
            continue
        s = data[key][dim].dropna()
        if not s.empty:
            series[rater] = s

    if len(series) < 2:
        return {"pearson_pairs": [], "alpha": float("nan")}

    rater_list = list(series.keys())
    all_items = sorted(set.union(*[set(s.index) for s in series.values()]))
    matrix = np.full((len(rater_list), len(all_items)), np.nan)
    item_idx = {item: j for j, item in enumerate(all_items)}
    for i, rater in enumerate(rater_list):
        for item, score in series[rater].items():
            matrix[i, item_idx[item]] = score

    pearson_pairs = []
    for i, j in combinations(range(len(rater_list)), 2):
        mask = ~(np.isnan(matrix[i]) | np.isnan(matrix[j]))
        if mask.sum() >= 2:
            r, p = stats.pearsonr(matrix[i][mask], matrix[j][mask])
            pearson_pairs.append({
                "pair": f"{rater_list[i]} vs {rater_list[j]}",
                "r": r, "p": p, "n": int(mask.sum()),
            })

    return {
        "pearson_pairs": pearson_pairs,
        "alpha": krippendorff_alpha_interval(matrix),
    }


# ---------------------------------------------------------------------------
# Significance test between two models
# ---------------------------------------------------------------------------

def wilcoxon_test(a: pd.Series, b: pd.Series) -> dict:
    """Wilcoxon signed-rank test on shared items (non-parametric, for Likert data)."""
    shared = a.index.intersection(b.index)
    if len(shared) < 10:
        return {"stat": float("nan"), "p": float("nan"), "n": len(shared)}
    try:
        stat, p = stats.wilcoxon(a[shared], b[shared], zero_method="wilcox")
    except ValueError:
        return {"stat": float("nan"), "p": float("nan"), "n": len(shared)}
    return {"stat": stat, "p": p, "n": len(shared)}


def build_comparison(
    scope: str, model_a: str, model_b: str, dim: str, a: pd.Series, b: pd.Series
) -> dict:
    """Wilcoxon result + display fields for one model-pair/dimension comparison.

    `q` starts as nan and is filled in by apply_fdr_correction() once every
    comparison in the family (Sections 3 + 6) has been built, so the FDR
    correction sees the whole family at once rather than one section at a time.
    """
    result = wilcoxon_test(a, b)
    shared = a.index.intersection(b.index)
    direction = ""
    if not np.isnan(result["stat"]) and len(shared) > 0:
        diff = (a[shared] - b[shared]).mean()
        direction = f"{model_a} > {model_b}" if diff > 0 else f"{model_b} > {model_a}"
    return {
        "scope": scope, "model_a": model_a, "model_b": model_b, "dim": dim,
        "n": result["n"], "stat": result["stat"], "p": result["p"],
        "q": float("nan"), "direction": direction,
    }


def apply_fdr_correction(comparisons: list[dict]) -> None:
    """Attach Benjamini-Hochberg FDR-adjusted p-values (q) in place.

    Every Wilcoxon test in the report (Sections 3 + 6) is corrected as one
    family, since they all address the same underlying question ("which
    models differ?") and are exactly the tests multiple-comparison
    correction is meant to protect. Comparisons with too little shared data
    to test (p is nan) are left out of the correction and stay nan.
    """
    ps = np.array([c["p"] for c in comparisons])
    valid = ~np.isnan(ps)
    if valid.sum() == 0:
        return
    qs = stats.false_discovery_control(ps[valid], method="bh")
    for c, q in zip((c for c, v in zip(comparisons, valid) if v), qs):
        c["q"] = q


# ---------------------------------------------------------------------------
# Formatting
# ---------------------------------------------------------------------------

def fmt_p(p: float) -> str:
    if np.isnan(p):
        return "n/a      "
    if p < 0.001:
        return "p < 0.001 ***"
    if p < 0.01:
        return f"p = {p:.3f} ** "
    if p < 0.05:
        return f"p = {p:.3f} *  "
    return f"p = {p:.3f}    "


def fmt_q(q: float) -> str:
    if np.isnan(q):
        return "q n/a      "
    if q < 0.001:
        return "q < 0.001 ***"
    if q < 0.01:
        return f"q = {q:.3f} ** "
    if q < 0.05:
        return f"q = {q:.3f} *  "
    return f"q = {q:.3f}    "


def section(title: str) -> None:
    tprint(f"\n{'='*65}")
    tprint(f"  {title}")
    tprint(f"{'='*65}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse keyword quality annotation results."
    )
    parser.add_argument(
        "--lang",
        choices=LANGUAGES,
        default=None,
        help="Restrict analysis to one language (default: all).",
    )
    args = parser.parse_args()
    languages = [args.lang] if args.lang else LANGUAGES

    os.makedirs(RESULTS, exist_ok=True)
    report_path = os.path.join(RESULTS, "keyword_quality_report.txt")

    models_by_lang = discover_models(languages)
    for lang in languages:
        models = models_by_lang[lang]
        tprint(f"[{lang.upper()}] models found: {', '.join(models) if models else '(none)'}")

    tprint("\nLoading completed annotation files ...")
    data = load_completed(languages, models_by_lang)
    if not data:
        tprint(f"\n[ERROR] No completed annotation files found in:\n  {COMPLETED}")
        save_text_report(report_path)
        sys.exit(1)

    found = sorted(f"{r}/{l}/{m}" for (r, l, m) in data)
    tprint(f"  Found {len(data)} file(s): {', '.join(found)}")

    # Aggregate per-item mean scores across the human panel only
    agg: dict[tuple[str, str], pd.DataFrame] = {}
    for lang in languages:
        for model in models_by_lang[lang]:
            scores = aggregate_scores(data, lang, model)
            if scores is not None:
                agg[(lang, model)] = scores

    # ------------------------------------------------------------------
    # Pre-pass: build every Wilcoxon comparison used in Sections 3 + 6
    # up front, so the Benjamini-Hochberg FDR correction sees the whole
    # family of tests at once (see apply_fdr_correction docstring).
    # ------------------------------------------------------------------
    section3_comparisons: list[dict] = []
    for lang in languages:
        models = models_by_lang[lang]
        for model_a, model_b in combinations(models, 2):
            key_a, key_b = (lang, model_a), (lang, model_b)
            if key_a not in agg or key_b not in agg:
                continue
            for dim in DIMENSIONS + ["composite"]:
                if dim == "composite":
                    a = agg[key_a][DIMENSIONS].mean(axis=1)
                    b = agg[key_b][DIMENSIONS].mean(axis=1)
                else:
                    a = agg[key_a][dim].dropna()
                    b = agg[key_b][dim].dropna()
                section3_comparisons.append(build_comparison(lang, model_a, model_b, dim, a, b))
    section3_lookup = {
        (c["scope"], c["model_a"], c["model_b"], c["dim"]): c for c in section3_comparisons
    }

    models_all_langs: list[str] = []
    pooled: dict[str, pd.DataFrame] = {}
    composites: dict[str, pd.Series] = {}
    section6_comparisons: list[dict] = []
    if len(languages) > 1:
        candidate_models = set(models_by_lang[languages[0]])
        for lang in languages[1:]:
            candidate_models &= set(models_by_lang[lang])
        models_all_langs = sorted(candidate_models)

        # Items are paired across languages by query_id: EN/DE/SK query_ids
        # refer to the same underlying query (translated), so pooling by
        # (lang, query_id) keeps every item unique while still allowing a
        # paired signed-rank test across the full item set.
        for model in models_all_langs:
            frames = []
            for lang in languages:
                key = (lang, model)
                if key not in agg:
                    continue
                df = agg[key].copy()
                df.index = pd.MultiIndex.from_tuples(
                    [(lang, qid) for qid in df.index], names=["lang", "query_id"]
                )
                frames.append(df)
            if frames:
                pooled[model] = pd.concat(frames)
                composites[model] = pooled[model][DIMENSIONS].mean(axis=1)

        for model_a, model_b in combinations(models_all_langs, 2):
            if model_a not in pooled or model_b not in pooled:
                continue
            for dim in DIMENSIONS + ["composite"]:
                if dim == "composite":
                    a, b = composites[model_a], composites[model_b]
                else:
                    a = pooled[model_a][dim].dropna()
                    b = pooled[model_b][dim].dropna()
                section6_comparisons.append(build_comparison("ALL", model_a, model_b, dim, a, b))
    section6_lookup = {
        (c["model_a"], c["model_b"], c["dim"]): c for c in section6_comparisons
    }

    apply_fdr_correction(section3_comparisons + section6_comparisons)

    # ------------------------------------------------------------------
    # 1. Mean scores per language × model × dimension  (human panel)
    # ------------------------------------------------------------------
    section("1. Mean Scores per Dimension  (human panel: annotator1 + annotator2)")

    for lang in languages:
        tprint(f"\n  [{lang.upper()}]")
        header = f"  {'Dimension':<30}  {'Model':<20}  {'N':>4}  {'Mean':>6}  {'Std':>6}  {'Median':>6}"
        tprint(header)
        tprint(f"  {'-'*72}")
        for dim in DIMENSIONS:
            for model in models_by_lang[lang]:
                key = (lang, model)
                if key not in agg:
                    tprint(f"  {dim:<30}  {model:<20}  {'—':>4}")
                    continue
                col = agg[key][dim].dropna()
                tprint(
                    f"  {dim:<30}  {model:<20}  {len(col):>4}  "
                    f"{col.mean():>6.3f}  {col.std():>6.3f}  {col.median():>6.1f}"
                )

    # ------------------------------------------------------------------
    # 2. Composite score (mean of all 3 dimensions)
    # ------------------------------------------------------------------
    section("2. Composite Score  (mean of all 3 dimensions, human panel)")

    for lang in languages:
        tprint(f"\n  [{lang.upper()}]")
        for model in models_by_lang[lang]:
            key = (lang, model)
            if key not in agg:
                continue
            composite = agg[key][DIMENSIONS].mean(axis=1)
            tprint(
                f"  {model:<20}  N={len(composite)}  "
                f"mean={composite.mean():.3f}  std={composite.std():.3f}  "
                f"median={composite.median():.1f}"
            )

    # ------------------------------------------------------------------
    # 3. Significance tests between every pair of models (Wilcoxon signed-rank)
    # ------------------------------------------------------------------
    section("3. Significance Tests  (Wilcoxon signed-rank, every model pair, human panel)")
    tprint(
        "  p = raw p-value.  q = Benjamini-Hochberg FDR-adjusted p-value, corrected\n"
        "  across all Wilcoxon tests in this report (Sections 3 + 6 combined) — use q,\n"
        "  not p, as the significance verdict once multiple testing is accounted for."
    )

    for lang in languages:
        tprint(f"\n  [{lang.upper()}]")
        models = models_by_lang[lang]
        if len(models) < 2:
            tprint("    Insufficient models for comparison.")
            continue
        for model_a, model_b in combinations(models, 2):
            key_a, key_b = (lang, model_a), (lang, model_b)
            if key_a not in agg or key_b not in agg:
                continue
            tprint(f"\n    {model_a} vs {model_b}")
            for dim in DIMENSIONS + ["composite"]:
                c = section3_lookup[(lang, model_a, model_b, dim)]
                label = f"{dim:<30}" if dim != "composite" else f"{'[composite]':<30}"
                tprint(
                    f"    {label}  n={c['n']:>3}  "
                    f"W={c['stat']:>8.1f}  {fmt_p(c['p'])}  {fmt_q(c['q'])}  ({c['direction']})"
                )

    # ------------------------------------------------------------------
    # 4. Inter-annotator agreement per dimension  (human panel only)
    # ------------------------------------------------------------------
    section("4. Inter-Annotator Agreement  (human panel only, per dimension)")

    for lang in languages:
        for model in models_by_lang[lang]:
            tprint(f"\n  [{lang.upper()} / {model}]")
            any_data = any((rater, lang, model) in data for rater in HUMAN_ANNOTATORS)
            if not any_data:
                tprint("    No data.")
                continue
            for dim in DIMENSIONS:
                iaa = compute_iaa(data, lang, model, dim)
                alpha = iaa["alpha"]
                alpha_str = f"{alpha:.3f}" if not np.isnan(alpha) else " n/a"
                tprint(f"\n    {dim}")
                if not iaa["pearson_pairs"]:
                    tprint("      Fewer than 2 human annotators — cannot compute agreement.")
                    continue
                for pair in iaa["pearson_pairs"]:
                    tprint(
                        f"      {pair['pair']:<35}  "
                        f"r = {pair['r']:>6.3f}  {fmt_p(pair['p'])}  (n={pair['n']})"
                    )
                tprint(f"      {'Krippendorff α (interval)':<35}  α = {alpha_str}")

    # ------------------------------------------------------------------
    # 5. LLM judge vs human-mean  (validation, not pooled into IAA above)
    # ------------------------------------------------------------------
    section("5. LLM Judge vs Human Mean  (validation only)")

    for lang in languages:
        for model in models_by_lang[lang]:
            key = (lang, model)
            judge_key = (LLM_JUDGE, lang, model)
            if key not in agg or judge_key not in data:
                continue
            tprint(f"\n  [{lang.upper()} / {model}]")
            human = agg[key]
            judge = data[judge_key]
            for dim in DIMENSIONS + ["composite"]:
                h = human[DIMENSIONS].mean(axis=1) if dim == "composite" else human[dim].dropna()
                j = judge[DIMENSIONS].mean(axis=1) if dim == "composite" else judge[dim].dropna()
                shared = h.index.intersection(j.index)
                if len(shared) < 2:
                    tprint(f"    {dim:<30}  insufficient overlap")
                    continue
                r, p = stats.pearsonr(h[shared], j[shared])
                bias = (j[shared] - h[shared]).mean()
                label = f"{dim:<30}" if dim != "composite" else f"{'[composite]':<30}"
                tprint(
                    f"    {label}  n={len(shared):>3}  "
                    f"r = {r:>6.3f}  {fmt_p(p)}  "
                    f"mean(llm - human) = {bias:+.3f}"
                )

    # ------------------------------------------------------------------
    # 6. Cross-language summary (single model across every analysed language)
    # ------------------------------------------------------------------
    if len(languages) > 1:
        section("6. Cross-Language Summary  (models present in every analysed language)")

        if not models_all_langs:
            tprint("\n    No model has completed annotations in every analysed language.")
        else:
            tprint(
                f"\n  Pooled composite score across {', '.join(l.upper() for l in languages)}  "
                f"(unweighted, one row per language x query_id)"
            )
            header = f"  {'Model':<20}  {'N':>4}  {'Mean':>6}  {'Std':>6}  {'Median':>6}"
            tprint(header)
            tprint(f"  {'-'*52}")
            for model in models_all_langs:
                comp = composites[model]
                tprint(
                    f"  {model:<20}  {len(comp):>4}  "
                    f"{comp.mean():>6.3f}  {comp.std():>6.3f}  {comp.median():>6.1f}"
                )

            if len(models_all_langs) >= 2:
                tprint(
                    "\n  Pairwise significance (Wilcoxon signed-rank, items paired by\n"
                    "  language + query_id). p/q as in Section 3 — q is FDR-corrected\n"
                    "  jointly with every Section 3 test."
                )
                for model_a, model_b in combinations(models_all_langs, 2):
                    tprint(f"\n    {model_a} vs {model_b}")
                    for dim in DIMENSIONS + ["composite"]:
                        c = section6_lookup[(model_a, model_b, dim)]
                        label = f"{dim:<30}" if dim != "composite" else f"{'[composite]':<30}"
                        tprint(
                            f"    {label}  n={c['n']:>3}  "
                            f"W={c['stat']:>8.1f}  {fmt_p(c['p'])}  {fmt_q(c['q'])}  ({c['direction']})"
                        )

    save_text_report(report_path)
    tprint(f"\n  Text report  → {os.path.relpath(report_path, ROOT)}")
    tprint("\nDone.\n")


if __name__ == "__main__":
    main()
