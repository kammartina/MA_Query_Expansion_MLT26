"""
Keyword quality annotation analysis — cross-language model comparison.

Goal: choose a single keyword-generation model to use across all three
languages (EN, DE, SK), rather than a different model per language.

Method:
  1. Two human annotators (annotator1, annotator2) each scored the same 100
     queries per language x model on three dimensions (semantic_relevance,
     expansion_quality, linguistic_appropriateness; 1-5 Likert scale).
  2. Per item, the two annotators' scores are averaged into one human-panel
     mean per dimension. The composite score per item is the mean of the
     three dimensions.
  3. Only models with completed annotations in EVERY analysed language
     qualify for the comparison (this excludes language-specific tuned
     variants, e.g. the SK-only model).
  4. Items are pooled across languages, paired by (language, query_id):
     EN/DE/SK query_ids refer to the same underlying query in translation,
     so each (language, query_id) pair is one paired observation.
  5. Models are ranked by pooled composite mean. Every model pair is
     compared with a Wilcoxon signed-rank test (non-parametric, appropriate
     for ordinal/Likert data) on the paired items.
  6. All pairwise tests (3 dimensions + composite, every model pair) are
     corrected jointly via Benjamini-Hochberg FDR; q (not raw p) is the
     significance verdict.

Input (annotation/keyword_quality/completed/), 2 human annotators only --
the llm_judge_*.csv files present in the same directory are deliberately
NOT read here (discover_models' glob pattern is annotator?_..., a single
wildcard character that only matches "annotator1"/"annotator2"):
    annotator{1,2}_{en,de,sk}_{model}.csv
Each file must have columns:
    query_id, semantic_relevance, expansion_quality, linguistic_appropriateness

Output:
    annotation/keyword_quality/results/keyword_quality_report.txt

Usage:
    python scripts/08_keyword_quality_analysis.py
    (no CLI arguments implemented)
"""

import glob
import os
import re
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

ROOT             = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPLETED        = os.path.join(ROOT, "annotation", "keyword_quality", "completed")
RESULTS          = os.path.join(ROOT, "annotation", "keyword_quality", "results")
HUMAN_ANNOTATORS = ["annotator1", "annotator2"]
LANGUAGES        = ["en", "de", "sk"]
DIMENSIONS = [
    "semantic_relevance",
    "expansion_quality",
    "linguistic_appropriateness",
]

RATER_RE = re.compile(r"^(?:annotator\d+)_(.+)$")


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


def section(title: str) -> None:
    tprint(f"\n{'='*65}")
    tprint(f"  {title}")
    tprint(f"{'='*65}")


# ---------------------------------------------------------------------------
# Discovery + loading
# ---------------------------------------------------------------------------

def discover_models(languages: list[str]) -> dict[str, list[str]]:
    """Find all model names with completed human-annotation files, per language."""
    models_by_lang: dict[str, list[str]] = {}
    for lang in languages:
        pattern = os.path.join(COMPLETED, f"annotator?_{lang}_*.csv")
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


def load_completed(
    languages: list[str], models_by_lang: dict[str, list[str]]
) -> dict[tuple[str, str, str], pd.DataFrame]:
    """Return {(rater, lang, model): DataFrame} for every file found."""
    data = {}
    for rater in HUMAN_ANNOTATORS:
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


def aggregate_scores(
    data: dict, lang: str, model: str, raters: list[str] = HUMAN_ANNOTATORS
) -> pd.DataFrame | None:
    """Average each dimension across the given raters for one lang x model cell."""
    frames = []
    for rater in raters:
        key = (rater, lang, model)
        if key in data:
            frames.append(data[key])
    if not frames:
        return None
    return pd.concat(frames).groupby("query_id")[DIMENSIONS].mean()


# ---------------------------------------------------------------------------
# Inter-annotator agreement (interval metric)
# ---------------------------------------------------------------------------

ALPHA_RELIABLE  = 0.800
ALPHA_TENTATIVE = 0.667


def krippendorff_alpha_interval(ratings: np.ndarray) -> float:
    """
    Krippendorff's alpha for interval data.

    ratings: 2-D array (n_annotators x n_items), np.nan for missing.

    Only values from pairable items (>=2 raters) count, for Do AND De alike --
    a single-rater item carries no agreement information and must not leak
    into the expected-disagreement pool. Verified against the reference
    `krippendorff` package for the 2-rater case this module always calls
    with (annotator1/annotator2); it does not generalise to 3+ raters with
    uneven coverage, which never occurs here.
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


def alpha_label(alpha: float) -> str:
    """Krippendorff's (2004) conventional reliability bands for alpha."""
    if np.isnan(alpha):
        return "n/a"
    if alpha >= ALPHA_RELIABLE:
        return "reliable"
    if alpha >= ALPHA_TENTATIVE:
        return "tentative"
    return "unreliable"


def pooled_alpha(data: dict, cells: list[tuple[str, str]], dim: str) -> tuple[float, int]:
    """Krippendorff's alpha for one dimension, pooling raw (pre-averaging)
    annotator1/annotator2 scores across every (lang, model) cell given.

    Each (lang, model, query_id) triple is treated as one rated item, so
    pooling across models/languages is valid -- alpha only needs one value
    per (item, rater) cell, not a shared item identity across cells.
    Returns (alpha, n_pairable_items).
    """
    per_rater: dict[str, dict[tuple, float]] = {r: {} for r in HUMAN_ANNOTATORS}
    for lang, model in cells:
        for rater in HUMAN_ANNOTATORS:
            key = (rater, lang, model)
            if key not in data:
                continue
            df = data[key]
            vals = df[DIMENSIONS].mean(axis=1) if dim == "composite" else df[dim]
            for qid, v in vals.items():
                if pd.notna(v):
                    per_rater[rater][(lang, model, qid)] = v

    items = sorted(set(per_rater[HUMAN_ANNOTATORS[0]]) | set(per_rater[HUMAN_ANNOTATORS[1]]))
    if not items:
        return float("nan"), 0
    matrix = np.full((len(HUMAN_ANNOTATORS), len(items)), np.nan)
    for i, rater in enumerate(HUMAN_ANNOTATORS):
        for j, item in enumerate(items):
            if item in per_rater[rater]:
                matrix[i, j] = per_rater[rater][item]
    n_pairable = int(np.sum(~np.isnan(matrix).any(axis=0)))
    return krippendorff_alpha_interval(matrix), n_pairable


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


def build_comparison(model_a: str, model_b: str, dim: str, a: pd.Series, b: pd.Series) -> dict:
    """Wilcoxon result + display fields for one model-pair/dimension comparison.

    `q` starts as nan and is filled in by apply_fdr_correction() once every
    comparison has been built, so the FDR correction sees the whole family
    of tests at once.
    """
    result = wilcoxon_test(a, b)
    shared = a.index.intersection(b.index)
    direction = ""
    if not np.isnan(result["stat"]) and len(shared) > 0:
        diff = (a[shared] - b[shared]).mean()
        direction = f"{model_a} > {model_b}" if diff > 0 else f"{model_b} > {model_a}"
    return {
        "model_a": model_a, "model_b": model_b, "dim": dim,
        "n": result["n"], "stat": result["stat"], "p": result["p"],
        "q": float("nan"), "direction": direction,
    }


def apply_fdr_correction(comparisons: list[dict]) -> None:
    """Attach Benjamini-Hochberg FDR-adjusted p-values (q) in place, as one family."""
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


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    os.makedirs(RESULTS, exist_ok=True)
    report_path = os.path.join(RESULTS, "keyword_quality_report.txt")

    section("Keyword Quality: Cross-Language Model Comparison")
    tprint(
        "Goal: pick a single keyword-generation model to use across all three\n"
        "languages (EN, DE, SK), instead of a different model per language."
    )
    tprint(
        "\nMethod:\n"
        "  - Two human annotators (annotator1, annotator2) scored the same 100\n"
        "    queries per language x model on 3 dimensions (semantic_relevance,\n"
        "    expansion_quality, linguistic_appropriateness; 1-5 Likert scale).\n"
        "  - Each item's two annotator scores are averaged into one human-panel\n"
        "    mean per dimension; the composite score is the mean of the 3\n"
        "    dimensions.\n"
        "  - Only models with completed annotations in EVERY language qualify\n"
        "    (excludes language-specific tuned variants, e.g. the SK-only model).\n"
        "  - Items are pooled across languages, paired by (language, query_id):\n"
        "    EN/DE/SK query_ids are the same underlying query in translation, so\n"
        "    each (language, query_id) is one paired observation.\n"
        "  - Models are ranked by pooled composite mean; every model pair is\n"
        "    compared with a Wilcoxon signed-rank test (non-parametric, fits\n"
        "    ordinal/Likert data) on the paired items.\n"
        "  - All pairwise tests (3 dimensions + composite, every model pair) are\n"
        "    corrected jointly via Benjamini-Hochberg FDR; q (not raw p) is the\n"
        "    significance verdict."
    )

    models_by_lang = discover_models(LANGUAGES)
    tprint("\nModels found per language:")
    for lang in LANGUAGES:
        found = ", ".join(models_by_lang[lang]) if models_by_lang[lang] else "(none)"
        tprint(f"  [{lang.upper()}] {found}")

    data = load_completed(LANGUAGES, models_by_lang)
    if not data:
        tprint(f"\n[ERROR] No completed annotation files found in:\n  {COMPLETED}")
        save_text_report(report_path)
        return

    agg: dict[tuple[str, str], pd.DataFrame] = {}
    for lang in LANGUAGES:
        for model in models_by_lang[lang]:
            scores = aggregate_scores(data, lang, model)
            if scores is not None:
                agg[(lang, model)] = scores

    candidate_models = set(models_by_lang[LANGUAGES[0]])
    for lang in LANGUAGES[1:]:
        candidate_models &= set(models_by_lang[lang])
    models_all_langs = sorted(candidate_models)

    excluded = sorted(set.union(*(set(m) for m in models_by_lang.values())) - candidate_models)
    if excluded:
        tprint(f"\nExcluded (not annotated in every language): {', '.join(excluded)}")

    if not models_all_langs:
        tprint("\n[ERROR] No model has completed annotations in every language.")
        save_text_report(report_path)
        return

    # ------------------------------------------------------------------
    # Inter-annotator agreement: are annotator1 and annotator2 reliable
    # enough to average? Everything from here on is computed on that
    # average, so this validates the step before relying on it.
    # ------------------------------------------------------------------
    section("Inter-Annotator Agreement (annotator1 vs annotator2)")
    tprint(
        "Method:\n"
        "  - Every result in this report is computed on the MEAN of\n"
        "    annotator1's and annotator2's scores per item. Averaging two\n"
        "    people's judgments is only meaningful if they broadly agree;\n"
        "    this section checks that before the averaged scores are used\n"
        "    for anything else.\n"
        "  - Krippendorff's alpha (interval-metric variant) measures agreement\n"
        "    on the raw, pre-averaging 1-5 scores: alpha = 1.0 is perfect\n"
        "    agreement, alpha = 0.0 is no better than chance, negative values\n"
        "    mean the two annotators systematically disagree.\n"
        "  - Conventional bands (Krippendorff, 2004): alpha >= 0.800 =\n"
        "    reliable, 0.667-0.800 = tentative (acceptable for exploratory\n"
        "    conclusions, which is the case here), below 0.667 = not reliable\n"
        "    enough to draw conclusions from.\n"
        "  - Computed over every item BOTH annotators scored (items scored by\n"
        "    only one annotator carry no agreement information and are\n"
        "    excluded), pooled across every annotated language x model --\n"
        "    including models later excluded from the cross-language\n"
        "    comparison -- since this checks the reliability of the\n"
        "    annotation process itself, not one specific model comparison.\n"
        "  - The composite alpha is computed on each annotator's OWN\n"
        "    composite (their personal mean of the 3 dimensions) BEFORE the\n"
        "    two annotators are averaged together -- averaging first would\n"
        "    artificially inflate agreement."
    )

    all_cells = [(lang, model) for lang in LANGUAGES for model in models_by_lang[lang]]

    tprint("\n  Overall (pooled across every annotated language x model):")
    for dim in DIMENSIONS + ["composite"]:
        alpha, n = pooled_alpha(data, all_cells, dim)
        label = f"{dim:<30}" if dim != "composite" else f"{'[composite]':<30}"
        alpha_str = f"{alpha:.3f}" if not np.isnan(alpha) else "  n/a"
        tprint(f"    {label}  n={n:>4}  alpha = {alpha_str}  ({alpha_label(alpha)})")

    tprint("\n  By language (pooled across that language's annotated models,")
    tprint("  composite only -- checks agreement isn't driven by one language):")
    for lang in LANGUAGES:
        lang_cells = [(lang, model) for model in models_by_lang[lang]]
        if not lang_cells:
            continue
        alpha, n = pooled_alpha(data, lang_cells, "composite")
        alpha_str = f"{alpha:.3f}" if not np.isnan(alpha) else "  n/a"
        tprint(f"    [{lang.upper()}]  n={n:>4}  composite alpha = {alpha_str}  ({alpha_label(alpha)})")

    # ------------------------------------------------------------------
    # Pool composite + per-dimension scores across languages, paired by
    # (language, query_id).
    # ------------------------------------------------------------------
    pooled: dict[str, pd.DataFrame] = {}
    composites: dict[str, pd.Series] = {}
    for model in models_all_langs:
        frames = []
        for lang in LANGUAGES:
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

    comparisons: list[dict] = []
    for model_a, model_b in combinations(models_all_langs, 2):
        if model_a not in pooled or model_b not in pooled:
            continue
        for dim in DIMENSIONS + ["composite"]:
            if dim == "composite":
                a, b = composites[model_a], composites[model_b]
            else:
                a, b = pooled[model_a][dim].dropna(), pooled[model_b][dim].dropna()
            comparisons.append(build_comparison(model_a, model_b, dim, a, b))
    apply_fdr_correction(comparisons)
    lookup = {(c["model_a"], c["model_b"], c["dim"]): c for c in comparisons}

    # ------------------------------------------------------------------
    # Results
    # ------------------------------------------------------------------
    section("Results: Pooled Scores Across EN + DE + SK")
    tprint("(unweighted, one row per language x query_id; composite = mean of 3 dimensions)\n")

    ranked = sorted(models_all_langs, key=lambda m: composites[m].mean(), reverse=True)

    header = f"  {'Model':<24}  {'N':>4}  {'Composite Mean':>15}  {'Std':>6}  {'Median':>6}"
    tprint(header)
    tprint(f"  {'-'*64}")
    for model in ranked:
        comp = composites[model]
        tprint(
            f"  {model:<24}  {len(comp):>4}  {comp.mean():>15.3f}  "
            f"{comp.std():>6.3f}  {comp.median():>6.1f}"
        )

    tprint("\n  Per-dimension means:")
    header2 = f"  {'Dimension':<30}  {'Model':<24}  {'N':>4}  {'Mean':>6}  {'Std':>6}  {'Median':>6}"
    tprint(header2)
    tprint(f"  {'-'*76}")
    for dim in DIMENSIONS:
        for model in ranked:
            col = pooled[model][dim].dropna()
            tprint(
                f"  {dim:<30}  {model:<24}  {len(col):>4}  "
                f"{col.mean():>6.3f}  {col.std():>6.3f}  {col.median():>6.1f}"
            )

    if len(models_all_langs) >= 2:
        section("Significance: Pairwise Wilcoxon Signed-Rank (FDR-corrected)")
        tprint(
            "  p = raw p-value.  q = Benjamini-Hochberg FDR-adjusted p-value, corrected\n"
            "  across every pairwise test above — use q, not p, as the significance\n"
            "  verdict once multiple testing is accounted for."
        )
        for model_a, model_b in combinations(models_all_langs, 2):
            tprint(f"\n  {model_a} vs {model_b}")
            for dim in DIMENSIONS + ["composite"]:
                c = lookup[(model_a, model_b, dim)]
                label = f"{dim:<30}" if dim != "composite" else f"{'[composite]':<30}"
                tprint(
                    f"    {label}  n={c['n']:>3}  W={c['stat']:>8.1f}  "
                    f"{fmt_p(c['p'])}  {fmt_q(c['q'])}  ({c['direction']})"
                )

    top = ranked[0]
    tprint(f"\nHighest pooled composite mean: {top} ({composites[top].mean():.3f})")

    save_text_report(report_path)
    tprint(f"\nText report -> {os.path.relpath(report_path, ROOT)}")
    tprint("\nDone.\n")


if __name__ == "__main__":
    main()
