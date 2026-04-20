"""
Direct Assessment (DA) analysis for translation quality annotation.

Reads completed annotation CSVs from annotation/translation_quality/completed/,
computes mean DA scores per system (Helsinki vs NLLB) and item type (queries vs
docs), applies per-annotator z-score standardisation following Graham et al.
(2017), measures inter-annotator agreement (Pearson r + Krippendorff's α),
and tests statistical significance between the two systems.

Expected input files (any subset present is handled gracefully):
    annotator{1,2,3}_queries_helsinki.csv
    annotator{1,2,3}_queries_nllb.csv
    annotator{1,2,3}_docs_helsinki.csv
    annotator{1,2,3}_docs_nllb.csv

Usage:
    python scripts/03a_direct_assessment_analysis.py
    python scripts/03a_direct_assessment_analysis.py --no-zscore   # raw scores only
"""

import argparse
import os
import sys
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPLETED  = os.path.join(ROOT, "annotation", "translation_quality", "completed")
ANNOTATORS = ["annotator1", "annotator2", "annotator3"]
SYSTEMS    = ["helsinki", "nllb-1.3b"]
TYPES      = ["queries", "docs"]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_completed() -> dict[tuple[str, str, str], pd.DataFrame]:
    """Return {(annotator, item_type, system): DataFrame} for every file found."""
    data = {}
    for ann in ANNOTATORS:
        for itype in TYPES:
            for sys_ in SYSTEMS:
                fname = f"{ann}_{itype}_{sys_}.csv"
                path = os.path.join(COMPLETED, fname)
                if not os.path.exists(path):
                    continue
                df = pd.read_csv(path)
                id_col = "query_id" if itype == "queries" else "doc_id"
                score_col = "da_score"
                if score_col not in df.columns or id_col not in df.columns:
                    print(f"  [!] Skipping {fname}: missing expected columns.")
                    continue
                df = df[[id_col, score_col]].rename(columns={id_col: "item_id"})
                df["da_score"] = pd.to_numeric(df["da_score"], errors="coerce")
                df = df.dropna(subset=["da_score"])
                if df.empty:
                    print(f"  [!] Skipping {fname}: no valid scores found.")
                    continue
                data[(ann, itype, sys_)] = df
    return data


# ---------------------------------------------------------------------------
# Z-score standardisation (Graham et al. 2017)
# ---------------------------------------------------------------------------

def zscore_annotator(df: pd.DataFrame) -> pd.DataFrame:
    """Return copy of df with da_score replaced by z-standardised scores."""
    df = df.copy()
    mean = df["da_score"].mean()
    std  = df["da_score"].std(ddof=1)
    if std == 0 or np.isnan(std):
        df["da_score"] = 0.0
    else:
        df["da_score"] = (df["da_score"] - mean) / std
    return df


# ---------------------------------------------------------------------------
# Krippendorff's alpha (interval metric)
# ---------------------------------------------------------------------------

def krippendorff_alpha_interval(ratings: np.ndarray) -> float:
    """
    Compute Krippendorff's alpha for interval data.

    ratings: 2-D array of shape (n_annotators, n_items).
             np.nan for missing values.
    """
    n_ann, n_items = ratings.shape

    # Observed disagreement
    o_num, o_den = 0.0, 0.0
    for i in range(n_items):
        col = ratings[:, i]
        valid = col[~np.isnan(col)]
        m = len(valid)
        if m < 2:
            continue
        for a, b in combinations(valid, 2):
            o_num += (a - b) ** 2
        o_den += m * (m - 1) / 2

    if o_den == 0:
        return float("nan")
    Do = o_num / o_den

    # Expected disagreement
    all_vals = ratings[~np.isnan(ratings)]
    n = len(all_vals)
    if n < 2:
        return float("nan")
    e_num = sum(
        (all_vals[i] - all_vals[j]) ** 2
        for i in range(n)
        for j in range(i + 1, n)
    )
    De = e_num / (n * (n - 1) / 2)

    if De == 0:
        return float("nan")
    return 1.0 - Do / De


# ---------------------------------------------------------------------------
# Inter-annotator agreement
# ---------------------------------------------------------------------------

def compute_iaa(data: dict, itype: str, sys_: str, use_zscore: bool) -> dict:
    """Pearson r (all pairs) + Krippendorff's alpha for one itype × system cell."""
    frames = {}
    for ann in ANNOTATORS:
        key = (ann, itype, sys_)
        if key not in data:
            continue
        df = zscore_annotator(data[key]) if use_zscore else data[key].copy()
        frames[ann] = df.set_index("item_id")["da_score"]

    if len(frames) < 2:
        return {"pearson_pairs": [], "alpha": float("nan")}

    ann_list = list(frames.keys())
    all_items = sorted(set.union(*[set(s.index) for s in frames.values()]))
    matrix = np.full((len(ann_list), len(all_items)), np.nan)
    for i, ann in enumerate(ann_list):
        for j, item in enumerate(all_items):
            if item in frames[ann].index:
                matrix[i, j] = frames[ann][item]

    pearson_pairs = []
    for i, j in combinations(range(len(ann_list)), 2):
        a_scores, b_scores = matrix[i], matrix[j]
        mask = ~(np.isnan(a_scores) | np.isnan(b_scores))
        if mask.sum() >= 2:
            r, p = stats.pearsonr(a_scores[mask], b_scores[mask])
            pearson_pairs.append({
                "pair": f"{ann_list[i]} vs {ann_list[j]}",
                "r": r,
                "p": p,
                "n": int(mask.sum()),
            })

    alpha = krippendorff_alpha_interval(matrix)
    return {"pearson_pairs": pearson_pairs, "alpha": alpha}


# ---------------------------------------------------------------------------
# Mean DA scores + significance test
# ---------------------------------------------------------------------------

def mean_scores(data: dict, itype: str, sys_: str, use_zscore: bool) -> pd.Series | None:
    """Aggregate z-standardised (or raw) scores across all annotators for one cell."""
    parts = []
    for ann in ANNOTATORS:
        key = (ann, itype, sys_)
        if key not in data:
            continue
        df = zscore_annotator(data[key]) if use_zscore else data[key].copy()
        parts.append(df.set_index("item_id")["da_score"])

    if not parts:
        return None

    combined = pd.concat(parts).groupby("item_id").mean()
    return combined


def significance_test(a: pd.Series, b: pd.Series) -> dict:
    """Paired t-test on shared items between two score series."""
    shared = a.index.intersection(b.index)
    if len(shared) < 2:
        return {"t": float("nan"), "p": float("nan"), "n": len(shared)}
    t, p = stats.ttest_rel(a[shared], b[shared])
    return {"t": t, "p": p, "n": len(shared)}


# ---------------------------------------------------------------------------
# Reporting helpers
# ---------------------------------------------------------------------------

def fmt_p(p: float) -> str:
    if np.isnan(p):
        return "n/a"
    if p < 0.001:
        return "p < 0.001 ***"
    if p < 0.01:
        return f"p = {p:.3f} **"
    if p < 0.05:
        return f"p = {p:.3f} *"
    return f"p = {p:.3f}"


def section(title: str) -> None:
    print(f"\n{'='*60}")
    print(f"  {title}")
    print(f"{'='*60}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Analyse DA annotation results for translation quality."
    )
    parser.add_argument(
        "--no-zscore",
        action="store_true",
        help="Use raw scores instead of per-annotator z-score standardisation.",
    )
    args = parser.parse_args()
    use_zscore = not args.no_zscore

    print("Loading completed annotation files ...")
    data = load_completed()
    if not data:
        print(f"\n[ERROR] No completed annotation files found in:\n  {COMPLETED}")
        sys.exit(1)

    found = sorted(f"{a}/{t}/{s}" for (a, t, s) in data)
    print(f"  Found {len(data)} file(s): {', '.join(found)}")
    score_type = "z-standardised" if use_zscore else "raw"
    print(f"  Score type: {score_type}")

    # ------------------------------------------------------------------
    # 1. Mean DA scores per system × item type
    # ------------------------------------------------------------------
    section("1. Mean DA Scores  (Helsinki vs NLLB)")

    all_scores: dict[tuple[str, str], pd.Series] = {}
    header = f"  {'Item type':<10}  {'System':<10}  {'N items':>7}  {'Mean':>7}  {'Std':>7}  {'Median':>7}"
    print(header)
    print(f"  {'-'*60}")

    for itype in TYPES:
        for sys_ in SYSTEMS:
            scores = mean_scores(data, itype, sys_, use_zscore)
            if scores is None or scores.empty:
                print(f"  {itype:<10}  {sys_:<10}  {'—':>7}")
                continue
            all_scores[(itype, sys_)] = scores
            print(
                f"  {itype:<10}  {sys_:<10}  {len(scores):>7}  "
                f"{scores.mean():>7.3f}  {scores.std():>7.3f}  {scores.median():>7.3f}"
            )

    # ------------------------------------------------------------------
    # 2. Significance tests: Helsinki vs NLLB
    # ------------------------------------------------------------------
    section("2. Statistical Significance  (Helsinki vs NLLB, paired t-test)")

    for itype in TYPES:
        hel = all_scores.get((itype, "helsinki"))
        nll = all_scores.get((itype, "nllb-1.3b"))
        if hel is None or nll is None:
            print(f"  {itype}: insufficient data for comparison.")
            continue
        result = significance_test(hel, nll)
        direction = ""
        if not np.isnan(result["t"]):
            direction = "Helsinki > NLLB" if result["t"] > 0 else "NLLB > Helsinki"
        print(
            f"  {itype:<8}  n={result['n']}  t={result['t']:>7.3f}  "
            f"{fmt_p(result['p'])}  ({direction})"
        )

    # ------------------------------------------------------------------
    # 3. Inter-annotator agreement
    # ------------------------------------------------------------------
    section("3. Inter-Annotator Agreement")

    for itype in TYPES:
        for sys_ in SYSTEMS:
            iaa = compute_iaa(data, itype, sys_, use_zscore)
            print(f"\n  [{itype} / {sys_}]")
            if not iaa["pearson_pairs"]:
                print("    Fewer than 2 annotators — cannot compute agreement.")
                continue
            for pair in iaa["pearson_pairs"]:
                print(
                    f"    {pair['pair']:<35}  r = {pair['r']:>6.3f}  "
                    f"{fmt_p(pair['p'])}  (n={pair['n']})"
                )
            alpha = iaa["alpha"]
            alpha_str = f"{alpha:.3f}" if not np.isnan(alpha) else "n/a"
            print(f"    {'Krippendorff α (interval)':<35}  α = {alpha_str}")

    # ------------------------------------------------------------------
    # 4. Per-system summary across both item types
    # ------------------------------------------------------------------
    section("4. Overall System Comparison (queries + docs combined)")

    for sys_ in SYSTEMS:
        parts = [all_scores[(t, sys_)] for t in TYPES if (t, sys_) in all_scores]
        if not parts:
            continue
        combined = pd.concat(parts)
        print(f"  {sys_:<10}  N={len(combined)}  mean={combined.mean():.3f}  std={combined.std():.3f}")

    # Combined significance test
    hel_all = pd.concat([all_scores[(t, "helsinki")]   for t in TYPES if (t, "helsinki")   in all_scores]) if any((t, "helsinki")   in all_scores for t in TYPES) else None
    nll_all = pd.concat([all_scores[(t, "nllb-1.3b")] for t in TYPES if (t, "nllb-1.3b") in all_scores]) if any((t, "nllb-1.3b") in all_scores for t in TYPES) else None
    if hel_all is not None and nll_all is not None:
        result = significance_test(hel_all, nll_all)
        direction = ""
        if not np.isnan(result["t"]):
            direction = "Helsinki > NLLB" if result["t"] > 0 else "NLLB > Helsinki"
        print(
            f"\n  Combined t-test  n={result['n']}  t={result['t']:.3f}  "
            f"{fmt_p(result['p'])}  ({direction})"
        )

    print("\n")


if __name__ == "__main__":
    main()
