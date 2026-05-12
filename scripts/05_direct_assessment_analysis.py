"""
Direct Assessment (DA) analysis for translation quality annotation.

Reads completed annotation CSVs from annotation/translation_quality/completed/,
computes mean DA scores per system and item type (queries vs docs), applies
per-annotator z-score standardisation following Graham et al. (2017), measures
inter-annotator agreement (Pearson r + Krippendorff's alpha), and tests
statistical significance between all pairs of systems.

Expected input files (any subset present is handled gracefully):
    annotator{1,2,3}_queries_helsinki.csv
    annotator{1,2,3}_queries_nllb-1.3b.csv
    annotator{1,2,3}_queries_nllb-3.3b.csv
    annotator{1,2,3}_queries_madlad-7b.csv
    annotator{1,2,3}_docs_helsinki.csv
    annotator{1,2,3}_docs_nllb-1.3b.csv
    annotator{1,2,3}_docs_nllb-3.3b.csv
    annotator{1,2,3}_docs_madlad-7b.csv

Output (annotation/translation_quality/results/):
    da_analysis_report.txt          full text report
    table_mean_scores.png           mean DA scores per system x item type
    table_significance.png          all-pairs significance test results
    table_iaa.png                   inter-annotator agreement
    table_overall.png               overall system ranking
    bar_mean_scores.png             grouped bar chart: mean scores by system and type
    box_score_distributions.png     box plots of score distributions per system
    bar_overall.png                 overall system comparison bar chart
    heatmap_significance.png        pairwise significance p-value heatmap

Usage:
    python scripts/05_direct_assessment_analysis.py
    python scripts/05_direct_assessment_analysis.py --no-zscore   # raw scores only
"""

import argparse
import os
import sys
from itertools import combinations

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

ROOT       = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPLETED  = os.path.join(ROOT, "annotation", "translation_quality", "completed")
RESULTS    = os.path.join(ROOT, "annotation", "translation_quality", "results")
ANNOTATORS = ["annotator1", "annotator2", "annotator3"]
SYSTEMS    = ["helsinki", "nllb-1.3b", "nllb-3.3b", "madlad-7b"]
SYSTEM_LABELS = {
    "helsinki":  "Helsinki-NLP",
    "nllb-1.3b": "NLLB-1.3B",
    "nllb-3.3b": "NLLB-3.3B",
    "madlad-7b": "MADLAD-7B",
}
TYPES  = ["queries", "docs"]
COLORS = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]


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


def _mpl_style() -> str:
    for name in ("seaborn-v0_8-whitegrid", "seaborn-whitegrid"):
        if name in plt.style.available:
            return name
    return "default"


def save_table_png(df: pd.DataFrame, title: str, path: str) -> None:
    """Render a DataFrame as a PNG image."""
    n_rows, n_cols = df.shape
    fig_w = max(7, n_cols * 2.0)
    fig_h = max(2, n_rows * 0.55 + 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.axis("off")

    tbl = ax.table(
        cellText=[[str(v) for v in row] for row in df.values],
        colLabels=list(df.columns),
        rowLabels=list(df.index),
        loc="center",
        cellLoc="center",
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1.0, 1.7)

    for j in range(n_cols):
        tbl[0, j].set_facecolor("#4C72B0")
        tbl[0, j].set_text_props(color="white", fontweight="bold")
    for i in range(1, n_rows + 1):
        tbl[i, -1].set_facecolor("#F0F0F0")

    ax.set_title(title, fontsize=12, fontweight="bold", pad=16)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    tprint(f"  Saved table  → {os.path.relpath(path, ROOT)}")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_completed() -> dict[tuple[str, str, str], pd.DataFrame]:
    """Return {(annotator, item_type, system): DataFrame} for every file found."""
    data: dict[tuple[str, str, str], pd.DataFrame] = {}
    for ann in ANNOTATORS:
        for itype in TYPES:
            for sys_ in SYSTEMS:
                fname = f"{ann}_{itype}_{sys_}.csv"
                path = os.path.join(COMPLETED, fname)
                if not os.path.exists(path):
                    continue
                df = pd.read_csv(path, sep=None, engine="python")
                id_col = "query_id" if itype == "queries" else "doc_id"
                if "da_score" not in df.columns or id_col not in df.columns:
                    tprint(f"  [!] Skipping {fname}: missing expected columns.")
                    continue
                df = df[[id_col, "da_score"]].rename(columns={id_col: "item_id"})
                df["da_score"] = pd.to_numeric(df["da_score"], errors="coerce")
                df = df.dropna(subset=["da_score"])
                if df.empty:
                    tprint(f"  [!] Skipping {fname}: no valid scores found.")
                    continue
                data[(ann, itype, sys_)] = df
    return data


# ---------------------------------------------------------------------------
# Z-score standardisation (Graham et al. 2017)
# ---------------------------------------------------------------------------

def _zscore_params(data: dict, ann: str) -> tuple[float, float]:
    """Global mean and std for one annotator across ALL their files."""
    all_vals = pd.concat(
        [data[key]["da_score"] for key in data if key[0] == ann]
    )
    return float(all_vals.mean()), float(all_vals.std(ddof=1))


def _apply_zscore(df: pd.DataFrame, mean: float, std: float) -> pd.DataFrame:
    """Return copy of df with da_score replaced by z-scores using given params."""
    df = df.copy()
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

    ratings: 2-D array (n_annotators, n_items); np.nan for missing values.
    """
    _, n_items = ratings.shape

    o_num, o_den = 0.0, 0.0
    for i in range(n_items):
        col   = ratings[:, i]
        valid = col[~np.isnan(col)]
        m     = len(valid)
        if m < 2:
            continue
        for a, b in combinations(valid, 2):
            o_num += (a - b) ** 2
        o_den += m * (m - 1) / 2

    if o_den == 0:
        return float("nan")
    Do = o_num / o_den

    all_vals = ratings[~np.isnan(ratings)]
    n = len(all_vals)
    if n < 2:
        return float("nan")
    De = sum(
        (all_vals[i] - all_vals[j]) ** 2
        for i in range(n)
        for j in range(i + 1, n)
    ) / (n * (n - 1) / 2)

    return float("nan") if De == 0 else 1.0 - Do / De


# ---------------------------------------------------------------------------
# Inter-annotator agreement
# ---------------------------------------------------------------------------

def compute_iaa(data: dict, itype: str, sys_: str, use_zscore: bool) -> dict:
    """Pearson r (all pairs) + Krippendorff's alpha for one itype x system cell."""
    frames: dict[str, pd.Series] = {}
    for ann in ANNOTATORS:
        key = (ann, itype, sys_)
        if key not in data:
            continue
        if use_zscore:
            mu, sigma = _zscore_params(data, ann)
            df = _apply_zscore(data[key], mu, sigma)
        else:
            df = data[key].copy()
        frames[ann] = df.set_index("item_id")["da_score"]

    if len(frames) < 2:
        return {"pearson_pairs": [], "alpha": float("nan")}

    ann_list  = list(frames.keys())
    all_items = sorted(set.union(*[set(s.index) for s in frames.values()]))
    matrix    = np.full((len(ann_list), len(all_items)), np.nan)
    for i, ann in enumerate(ann_list):
        for j, item in enumerate(all_items):
            if item in frames[ann].index:
                matrix[i, j] = frames[ann][item]

    pearson_pairs = []
    for i, j in combinations(range(len(ann_list)), 2):
        mask = ~(np.isnan(matrix[i]) | np.isnan(matrix[j]))
        if mask.sum() >= 2:
            r, p = stats.pearsonr(matrix[i][mask], matrix[j][mask])
            pearson_pairs.append({
                "pair": f"{ann_list[i]} vs {ann_list[j]}",
                "r": r, "p": p, "n": int(mask.sum()),
            })

    return {"pearson_pairs": pearson_pairs, "alpha": krippendorff_alpha_interval(matrix)}


# ---------------------------------------------------------------------------
# Mean DA scores + significance test
# ---------------------------------------------------------------------------

def mean_scores(
    data: dict, itype: str, sys_: str, use_zscore: bool
) -> pd.Series | None:
    """Aggregate scores across all annotators for one itype x system cell."""
    parts = []
    for ann in ANNOTATORS:
        key = (ann, itype, sys_)
        if key not in data:
            continue
        if use_zscore:
            mu, sigma = _zscore_params(data, ann)
            df = _apply_zscore(data[key], mu, sigma)
        else:
            df = data[key].copy()
        parts.append(df.set_index("item_id")["da_score"])
    if not parts:
        return None
    return pd.concat(parts).groupby("item_id").mean()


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
    if np.isnan(p):   return "n/a"
    if p < 0.001:     return "p < 0.001 ***"
    if p < 0.01:      return f"p = {p:.3f} **"
    if p < 0.05:      return f"p = {p:.3f} *"
    return f"p = {p:.3f}"


def section(title: str) -> None:
    tprint(f"\n{'='*62}")
    tprint(f"  {title}")
    tprint(f"{'='*62}")


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def plot_bar_mean_scores(
    all_scores: dict, score_type: str, path: str
) -> None:
    """Grouped bar chart: mean DA score per system x item type with SEM error bars."""
    plt.style.use(_mpl_style())
    active = [s for s in SYSTEMS if any((t, s) in all_scores for t in TYPES)]
    x     = np.arange(len(active))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    for k, itype in enumerate(TYPES):
        means, errs = [], []
        for sys_ in active:
            sc = all_scores.get((itype, sys_))
            means.append(sc.mean() if sc is not None else np.nan)
            errs.append(sc.sem()  if sc is not None else 0.0)
        offset = (k - 0.5) * width
        bars = ax.bar(
            x + offset, means, width,
            label=itype.capitalize(), color=COLORS[k],
            yerr=errs, capsize=4, alpha=0.85, error_kw={"elinewidth": 1.2},
        )
        for bar, m in zip(bars, means):
            if not np.isnan(m):
                va = "bottom" if m >= 0 else "top"
                offset_y = 0.02 if m >= 0 else -0.02
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    m + offset_y,
                    f"{m:.2f}", ha="center", va=va, fontsize=8, color="#333333",
                )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5,
               label="Annotator mean (z=0)")
    ax.set_xticks(x)
    ax.set_xticklabels([SYSTEM_LABELS[s] for s in active], fontsize=11)
    ax.set_ylabel(f"Mean DA score ({score_type})", fontsize=12)
    ax.set_title(
        "Mean Translation Quality by System and Item Type",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10, loc="upper left")
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    tprint(f"  Saved graph  → {os.path.relpath(path, ROOT)}")


def plot_box_distributions(
    data: dict, use_zscore: bool, path: str
) -> None:
    """Side-by-side box plots: score distributions per system for queries and docs."""
    plt.style.use(_mpl_style())
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    for ax, itype in zip(axes, TYPES):
        plot_data, labels = [], []
        for sys_ in SYSTEMS:
            parts = []
            for ann in ANNOTATORS:
                key = (ann, itype, sys_)
                if key not in data:
                    continue
                if use_zscore:
                    mu, sigma = _zscore_params(data, ann)
                    df = _apply_zscore(data[key], mu, sigma)
                else:
                    df = data[key].copy()
                parts.append(df["da_score"].values)
            if parts:
                plot_data.append(np.concatenate(parts))
                labels.append(SYSTEM_LABELS[sys_])

        if not plot_data:
            ax.set_title(f"{itype.capitalize()} — no data")
            continue

        bp = ax.boxplot(plot_data, patch_artist=True, notch=False,
                        medianprops={"color": "black", "linewidth": 1.5})
        ax.set_xticklabels(labels)
        for patch, color in zip(bp["boxes"], COLORS):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
        ax.set_title(itype.capitalize(), fontsize=13, fontweight="bold")
        ax.set_ylabel("DA score (z-standardised)" if use_zscore else "DA score (raw)",
                      fontsize=11)
        ax.tick_params(axis="x", labelsize=10)
        ax.grid(axis="y", alpha=0.4)

        legend_patches = [
            matplotlib.patches.Patch(facecolor=COLORS[k], alpha=0.7,
                                     label=SYSTEM_LABELS[s])
            for k, s in enumerate(
                [s for s in SYSTEMS if SYSTEM_LABELS[s] in labels]
            )
        ]
        ax.legend(handles=legend_patches, fontsize=9, loc="lower right")

    fig.suptitle(
        "Score Distributions by System and Item Type",
        fontsize=14, fontweight="bold",
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    tprint(f"  Saved graph  → {os.path.relpath(path, ROOT)}")


def plot_overall_bar(
    all_scores: dict, score_type: str, path: str
) -> None:
    """Bar chart of overall mean DA scores (queries + docs combined) per system."""
    plt.style.use(_mpl_style())
    active, means, sems = [], [], []
    for sys_ in SYSTEMS:
        parts = [all_scores[(t, sys_)] for t in TYPES if (t, sys_) in all_scores]
        if not parts:
            continue
        combined = pd.concat(parts)
        active.append(sys_)
        means.append(combined.mean())
        sems.append(combined.sem())

    if not active:
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    x    = np.arange(len(active))
    bars = ax.bar(
        x, means, color=COLORS[:len(active)],
        yerr=sems, capsize=5, alpha=0.85, error_kw={"elinewidth": 1.2},
    )
    for bar, m in zip(bars, means):
        va = "bottom" if m >= 0 else "top"
        offset_y = max(sems) * 0.15 if m >= 0 else -max(sems) * 0.15
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            m + offset_y,
            f"{m:.3f}", ha="center", va=va, fontsize=10, fontweight="bold",
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SYSTEM_LABELS[s] for s in active], fontsize=11)
    ax.set_ylabel(f"Mean DA score ({score_type})", fontsize=12)
    ax.set_title(
        "Overall Translation Quality — All Systems",
        fontsize=13, fontweight="bold",
    )
    legend_patches = [
        matplotlib.patches.Patch(facecolor=COLORS[k], alpha=0.85, label=SYSTEM_LABELS[s])
        for k, s in enumerate(active)
    ]
    ax.legend(handles=legend_patches, fontsize=10, loc="upper left")
    ax.grid(axis="y", alpha=0.4)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    tprint(f"  Saved graph  → {os.path.relpath(path, ROOT)}")


def plot_significance_heatmap(all_scores: dict, path: str) -> None:
    """Full symmetric heatmap of pairwise paired t-test results (queries+docs combined).

    Colour encodes |t|-statistic so the gradient reflects effect size rather than
    being dominated by a single extreme p-value.  Cells show exact p-values plus
    significance stars.  Diagonal shows system names on a grey background.
    """
    plt.style.use(_mpl_style())
    active = [s for s in SYSTEMS if any((itype, s) in all_scores for itype in TYPES)]
    n      = len(active)
    labels = [SYSTEM_LABELS[s] for s in active]

    combined = {}
    for sys_ in active:
        parts = [all_scores[(itype, sys_)] for itype in TYPES if (itype, sys_) in all_scores]
        if parts:
            combined[sys_] = pd.concat(parts)

    # Full symmetric |t| and p matrices; diagonal stays NaN (greyed out)
    t_mat = np.full((n, n), np.nan)
    p_mat = np.full((n, n), np.nan)
    for i in range(n):
        for j in range(n):
            if i != j and active[i] in combined and active[j] in combined:
                res = significance_test(combined[active[i]], combined[active[j]])
                if not np.isnan(res["t"]):
                    t_mat[i, j] = abs(res["t"])
                    p_mat[i, j] = res["p"]

    vmax = float(np.nanmax(t_mat)) * 1.05 if not np.all(np.isnan(t_mat)) else 10.0

    cmap = matplotlib.colormaps["YlOrRd"].copy()
    cmap.set_bad("#EBEBEB")

    fig, ax = plt.subplots(figsize=(8, 7))
    im = ax.imshow(
        np.ma.masked_invalid(t_mat), cmap=cmap,
        vmin=0, vmax=vmax, aspect="equal", interpolation="nearest",
    )

    # White cell borders
    for k in range(n + 1):
        ax.axhline(k - 0.5, color="white", linewidth=2, zorder=3)
        ax.axvline(k - 0.5, color="white", linewidth=2, zorder=3)

    for i in range(n):
        for j in range(n):
            if i == j:
                ax.text(j, i, labels[i], ha="center", va="center",
                        fontsize=9, color="#555555", style="italic", zorder=4)
            elif not np.isnan(p_mat[i, j]):
                p    = p_mat[i, j]
                tval = t_mat[i, j]
                stars = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
                p_str = (f"p={p:.1e}" if p < 1e-6 else
                         f"p={p:.2e}" if p < 0.001 else
                         f"p={p:.3f}")
                fgcolor = "white" if tval > vmax * 0.55 else "#222222"
                ax.text(j, i, f"{stars}\n{p_str}", ha="center", va="center",
                        fontsize=8.5, color=fgcolor,
                        fontweight="bold" if stars != "n.s." else "normal", zorder=4)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(labels, fontsize=10.5, rotation=25, ha="right")
    ax.set_yticklabels(labels, fontsize=10.5)

    cbar = plt.colorbar(im, ax=ax, shrink=0.8, pad=0.02)
    cbar.set_label("|t|-statistic (effect size)", fontsize=10)

    ax.set_title(
        "Pairwise Significance — Paired t-test\n(queries + docs combined)",
        fontsize=12, fontweight="bold", pad=12,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    tprint(f"  Saved graph  → {os.path.relpath(path, ROOT)}")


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
    args      = parser.parse_args()
    use_zscore = not args.no_zscore

    os.makedirs(RESULTS, exist_ok=True)

    tprint("Loading completed annotation files ...")
    data = load_completed()
    if not data:
        tprint(f"\n[ERROR] No completed annotation files found in:\n  {COMPLETED}")
        save_text_report(os.path.join(RESULTS, "da_analysis_report.txt"))
        sys.exit(1)

    found = sorted(f"{a}/{t}/{s}" for (a, t, s) in data)
    tprint(f"  Found {len(data)} file(s): {', '.join(found)}")
    score_type = "z-standardised" if use_zscore else "raw"
    tprint(f"  Score type : {score_type}")

    # ------------------------------------------------------------------
    # 1. Mean DA scores per system x item type
    # ------------------------------------------------------------------
    section("1. Mean DA Scores — All Systems")

    all_scores: dict[tuple[str, str], pd.Series] = {}
    rows_mean = []
    tprint(f"  {'Item type':<10}  {'System':<12}  {'N':>5}  {'Mean':>7}  {'Std':>7}  {'Median':>7}  {'SEM':>7}")
    tprint(f"  {'-'*62}")

    for itype in TYPES:
        for sys_ in SYSTEMS:
            sc = mean_scores(data, itype, sys_, use_zscore)
            if sc is None or sc.empty:
                tprint(f"  {itype:<10}  {sys_:<12}  {'—':>5}")
                continue
            all_scores[(itype, sys_)] = sc
            tprint(
                f"  {itype:<10}  {sys_:<12}  {len(sc):>5}  "
                f"{sc.mean():>7.3f}  {sc.std():>7.3f}  {sc.median():>7.3f}  {sc.sem():>7.3f}"
            )
            rows_mean.append({
                "Item type": itype, "System": SYSTEM_LABELS[sys_],
                "N": len(sc),
                "Mean": f"{sc.mean():.3f}", "Std": f"{sc.std():.3f}",
                "Median": f"{sc.median():.3f}", "SEM": f"{sc.sem():.3f}",
            })

    if rows_mean:
        df_mean = pd.DataFrame(rows_mean).set_index(["Item type", "System"])
        save_table_png(
            df_mean.reset_index(),
            f"Mean DA Scores per System and Item Type ({score_type})",
            os.path.join(RESULTS, "table_mean_scores.png"),
        )

    # ------------------------------------------------------------------
    # 2. Statistical significance — all system pairs
    # ------------------------------------------------------------------
    section("2. Statistical Significance — All System Pairs (paired t-test)")

    rows_sig = []
    for itype in TYPES:
        tprint(f"\n  [{itype}]")
        sys_present = [s for s in SYSTEMS if (itype, s) in all_scores]
        for s1, s2 in combinations(sys_present, 2):
            res = significance_test(all_scores[(itype, s1)], all_scores[(itype, s2)])
            direction = ""
            if not np.isnan(res["t"]):
                direction = (
                    f"{SYSTEM_LABELS[s1]} > {SYSTEM_LABELS[s2]}" if res["t"] > 0
                    else f"{SYSTEM_LABELS[s2]} > {SYSTEM_LABELS[s1]}"
                )
            tprint(
                f"    {SYSTEM_LABELS[s1]:<14} vs {SYSTEM_LABELS[s2]:<14}  "
                f"n={res['n']}  t={res['t']:>7.3f}  {fmt_p(res['p'])}  ({direction})"
            )
            rows_sig.append({
                "Item type": itype,
                "System A": SYSTEM_LABELS[s1], "System B": SYSTEM_LABELS[s2],
                "n": res["n"], "t": f"{res['t']:.3f}", "p": fmt_p(res["p"]),
                "Direction": direction,
            })

    if rows_sig:
        df_sig = pd.DataFrame(rows_sig).set_index(["Item type", "System A", "System B"])
        save_table_png(
            df_sig.reset_index(),
            f"Statistical Significance — All System Pairs ({score_type})",
            os.path.join(RESULTS, "table_significance.png"),
        )

    # ------------------------------------------------------------------
    # 3. Inter-annotator agreement
    # ------------------------------------------------------------------
    section("3. Inter-Annotator Agreement")

    rows_iaa = []
    for itype in TYPES:
        for sys_ in SYSTEMS:
            iaa = compute_iaa(data, itype, sys_, use_zscore)
            tprint(f"\n  [{itype} / {sys_}]")
            if not iaa["pearson_pairs"]:
                tprint("    Fewer than 2 annotators — cannot compute agreement.")
                alpha_str = "n/a"
            else:
                for pair in iaa["pearson_pairs"]:
                    tprint(
                        f"    {pair['pair']:<38}  r = {pair['r']:>6.3f}  "
                        f"{fmt_p(pair['p'])}  (n={pair['n']})"
                    )
                alpha_str = (
                    f"{iaa['alpha']:.3f}" if not np.isnan(iaa["alpha"]) else "n/a"
                )
                tprint(f"    {'Krippendorff alpha (interval)':<38}  alpha = {alpha_str}")

            for pair in iaa["pearson_pairs"]:
                rows_iaa.append({
                    "Item type": itype, "System": SYSTEM_LABELS[sys_],
                    "Pair": pair["pair"],
                    "r": f"{pair['r']:.3f}", "p": fmt_p(pair["p"]), "n": pair["n"],
                    "Krippendorff alpha": alpha_str,
                })

    if rows_iaa:
        df_iaa = pd.DataFrame(rows_iaa)
        save_table_png(
            df_iaa,
            f"Inter-Annotator Agreement ({score_type})",
            os.path.join(RESULTS, "table_iaa.png"),
        )

    # ------------------------------------------------------------------
    # 4. Overall system comparison (queries + docs combined)
    # ------------------------------------------------------------------
    section("4. Overall System Comparison (queries + docs combined)")

    rows_overall = []
    tprint(f"  {'System':<14}  {'N':>5}  {'Mean':>7}  {'Std':>7}  {'Median':>7}")
    tprint(f"  {'-'*48}")
    for sys_ in SYSTEMS:
        parts = [all_scores[(t, sys_)] for t in TYPES if (t, sys_) in all_scores]
        if not parts:
            continue
        comb = pd.concat(parts)
        tprint(
            f"  {SYSTEM_LABELS[sys_]:<14}  {len(comb):>5}  "
            f"{comb.mean():>7.3f}  {comb.std():>7.3f}  {comb.median():>7.3f}"
        )
        rows_overall.append({
            "System": SYSTEM_LABELS[sys_],
            "N": len(comb),
            "Mean": f"{comb.mean():.3f}",
            "Std": f"{comb.std():.3f}",
            "Median": f"{comb.median():.3f}",
        })

    tprint(f"\n  All-pairs significance (combined):")
    sys_present_all = [
        s for s in SYSTEMS
        if any((t, s) in all_scores for t in TYPES)
    ]
    combined_scores = {
        sys_: pd.concat([all_scores[(t, sys_)] for t in TYPES if (t, sys_) in all_scores])
        for sys_ in sys_present_all
    }
    for s1, s2 in combinations(sys_present_all, 2):
        res = significance_test(combined_scores[s1], combined_scores[s2])
        direction = ""
        if not np.isnan(res["t"]):
            direction = (
                f"{SYSTEM_LABELS[s1]} > {SYSTEM_LABELS[s2]}" if res["t"] > 0
                else f"{SYSTEM_LABELS[s2]} > {SYSTEM_LABELS[s1]}"
            )
        tprint(
            f"    {SYSTEM_LABELS[s1]:<14} vs {SYSTEM_LABELS[s2]:<14}  "
            f"n={res['n']}  t={res['t']:>7.3f}  {fmt_p(res['p'])}  ({direction})"
        )

    if rows_overall:
        df_overall = pd.DataFrame(rows_overall).set_index("System")
        save_table_png(
            df_overall.reset_index(),
            f"Overall System Comparison — Queries + Docs Combined ({score_type})",
            os.path.join(RESULTS, "table_overall.png"),
        )

    # ------------------------------------------------------------------
    # 5. Graphs
    # ------------------------------------------------------------------
    section("5. Generating Graphs")

    plot_bar_mean_scores(
        all_scores, score_type,
        os.path.join(RESULTS, "bar_mean_scores.png"),
    )
    plot_box_distributions(
        data, use_zscore,
        os.path.join(RESULTS, "box_score_distributions.png"),
    )
    plot_overall_bar(
        all_scores, score_type,
        os.path.join(RESULTS, "bar_overall.png"),
    )
    plot_significance_heatmap(
        all_scores,
        os.path.join(RESULTS, "heatmap_significance.png"),
    )

    # ------------------------------------------------------------------
    # Save text report
    # ------------------------------------------------------------------
    report_path = os.path.join(RESULTS, "da_analysis_report.txt")
    save_text_report(report_path)
    tprint(f"\n  Text report  → {os.path.relpath(report_path, ROOT)}")
    tprint("\nDone.\n")


if __name__ == "__main__":
    main()
