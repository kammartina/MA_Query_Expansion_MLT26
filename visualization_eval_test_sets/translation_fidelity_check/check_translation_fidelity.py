"""
Cross-lingual translation fidelity check for the evaluation sets (dev/test).

Motivated by manually spotting 4/20 sampled Slovak queries that were not
translations of their English counterpart at all -- e.g. query 394200 asks
"in what part of kentucky is cincinnati located" in EN/DE, but "in what part
of Slovakia is Bratislava located" in SK. Since dev_sk_madlad_7b.jsonl and
test_sk_madlad_7b.jsonl (scripts 03, 13) come from the same madlad-7b
translation step, this checks every query, not just the 20 sampled by hand.

Method: encode each query's EN, DE and SK text with the same off-the-shelf
encoder the pipeline evaluates with, then take cosine(EN, DE) and cosine(EN,
SK) per query_id (normalised embeddings, so cosine is a dot product). A
faithful translation keeps the same meaning, so it should land close to its
EN counterpart in embedding space; a mistranslation into a different topic
will not. This does not touch model quality or training data at all -- it
only checks whether the raw eval query text is trustworthy.

Outliers are flagged per (language, split) group with Tukey's IQR fence
(similarity < Q1 - 1.5*IQR), the standard boxplot outlier rule -- not an
arbitrary similarity cutoff picked by eye.

Input:
    data/processed/{dev,test}_en.jsonl
    data/processed/{dev,test}_de.jsonl
    data/processed/{dev,test}_sk_madlad_7b.jsonl

Output (written next to this script):
    translation_fidelity.csv            -- every query: text in both languages, similarity, outlier flag
    translation_fidelity_flagged.csv    -- only the flagged rows, sorted by similarity ascending, for hand-checking
    translation_fidelity.png            -- similarity distribution + flagged-rate, per split and language
    Summary is printed to stdout.

Usage:
    python visualization_eval_test_sets/translation_fidelity_check/check_translation_fidelity.py \
        2>&1 | tee logs/translation_fidelity_check.log

    All implemented arguments:
        --splits      dev test   which splits to check, default: both
        --langs       de sk      which non-English languages to check against EN, default: both
        --batch-size  N          encoding batch size, default: 128
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sentence_transformers import SentenceTransformer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))   # visualization_eval_test_sets/<subfolder>/ -> repo root
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUT_DIR = SCRIPT_DIR

BASE_MODEL = "Alibaba-NLP/gte-multilingual-base"   # scripts/16_evaluate_dev.py:82, the pipeline's evaluation encoder

SPLIT_FILES = {
    "dev":  {"en": "dev_en.jsonl",  "de": "dev_de.jsonl",  "sk": "dev_sk_madlad_7b.jsonl"},
    "test": {"en": "test_en.jsonl", "de": "test_de.jsonl", "sk": "test_sk_madlad_7b.jsonl"},
}

# Categorical slots 1-2 of the validated palette.
LANG_COLOURS = {"DE": "#2a78d6", "SK": "#eb6834"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"


def load_queries(path: str) -> dict[str, str]:
    queries = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            queries[row["query_id"]] = row["query"]
    return queries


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


def check_split(model: SentenceTransformer, split: str, langs: list[str], batch_size: int) -> list[dict]:
    files = SPLIT_FILES[split]
    en_queries = load_queries(os.path.join(PROCESSED_DIR, files["en"]))
    qids = list(en_queries)
    print(f"[{split}] {len(qids):,} EN queries")

    en_embs = encode(model, [en_queries[q] for q in qids], batch_size)

    records = []
    for lang in langs:
        lang_queries = load_queries(os.path.join(PROCESSED_DIR, files[lang]))
        missing = [q for q in qids if q not in lang_queries]
        if missing:
            print(f"  WARNING: {len(missing)} query_ids missing from {lang.upper()} -- skipped")
        present = [q for q in qids if q in lang_queries]

        lang_embs = encode(model, [lang_queries[q] for q in present], batch_size)
        en_subset = en_embs[[qids.index(q) for q in present]]
        sims = np.sum(en_subset * lang_embs, axis=1)   # normalised -> dot product == cosine

        print(f"  [{lang.upper()}] mean cosine to EN: {sims.mean():.4f}  (min {sims.min():.4f}, max {sims.max():.4f})")
        records.extend(
            {
                "split": split,
                "language": lang.upper(),
                "query_id": qid,
                "query_en": en_queries[qid],
                "query_lang": lang_queries[qid],
                "similarity": float(sim),
            }
            for qid, sim in zip(present, sims)
        )
    return records


def flag_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """Tukey's IQR fence, per (split, language) group -- the standard boxplot
    outlier rule, not a hand-picked similarity threshold."""
    def _flag(group: pd.Series) -> pd.Series:
        q1, q3 = group.quantile(0.25), group.quantile(0.75)
        lower_fence = q1 - 1.5 * (q3 - q1)
        return group < lower_fence

    df = df.copy()
    df["is_outlier"] = df.groupby(["split", "language"])["similarity"].transform(_flag)
    return df


def plot(df: pd.DataFrame, out_path: str) -> None:
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "grid.color": GRID, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "font.family": "sans-serif", "axes.grid.axis": "y",
    })
    splits = sorted(df["split"].unique())
    langs = sorted(df["language"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.2), gridspec_kw={"width_ratios": [1.3, 1]})

    sns.boxplot(
        data=df, x="split", y="similarity", hue="language", order=splits, hue_order=langs,
        palette=LANG_COLOURS, linewidth=1.2, fliersize=3, width=0.6, ax=axes[0],
    )
    axes[0].set_title("Cosine similarity to the EN query", loc="left", fontsize=13, color=INK, pad=10)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("cosine(EN, translation)  -- low = likely mistranslation", fontsize=9, color="#52514e")

    rate = (
        df.groupby(["split", "language"])["is_outlier"]
        .agg(lambda s: 100 * s.mean())
        .reset_index(name="outlier_pct")
    )
    sns.barplot(
        data=rate, x="split", y="outlier_pct", hue="language", order=splits, hue_order=langs,
        palette=LANG_COLOURS, width=0.6, ax=axes[1],
    )
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f", fontsize=8, color="#52514e", padding=2)
    axes[1].set_title("Flagged as outliers (Tukey IQR fence)", loc="left", fontsize=13, color=INK, pad=10)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("% of queries flagged", fontsize=9, color="#52514e")

    axes[0].legend_.remove()
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend_.remove()
    fig.legend(handles, labels, loc="upper right", ncol=2, frameon=False,
               bbox_to_anchor=(0.99, 1.0), fontsize=10)
    fig.suptitle("Translation fidelity of the evaluation sets: EN vs DE/SK",
                 x=0.011, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    print(f"\nWrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Check whether dev/test DE/SK queries are faithful translations of their EN counterpart.")
    parser.add_argument("--splits", nargs="+", default=list(SPLIT_FILES), choices=list(SPLIT_FILES))
    parser.add_argument("--langs", nargs="+", default=["de", "sk"], choices=["de", "sk"])
    parser.add_argument("--batch-size", type=int, default=128, help="Encoding batch size (default: 128).")
    args = parser.parse_args()

    print(f"Loading encoder: {BASE_MODEL}")
    model = SentenceTransformer(BASE_MODEL, trust_remote_code=True)
    model.eval()

    records = []
    for split in args.splits:
        records.extend(check_split(model, split, args.langs, args.batch_size))

    df = flag_outliers(pd.DataFrame(records))

    print("\n" + "=" * 62)
    summary = df.groupby(["split", "language"]).agg(
        n=("similarity", "size"),
        mean_sim=("similarity", "mean"),
        n_flagged=("is_outlier", "sum"),
    )
    summary["flagged_pct"] = 100 * summary["n_flagged"] / summary["n"]
    print(summary.round(3).to_string())
    print("=" * 62)

    csv_path = os.path.join(OUT_DIR, "translation_fidelity.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")

    flagged_path = os.path.join(OUT_DIR, "translation_fidelity_flagged.csv")
    flagged = df[df["is_outlier"]].sort_values("similarity")
    flagged.to_csv(flagged_path, index=False)
    print(f"Wrote {flagged_path} ({len(flagged)} rows -- hand-check these before deciding whether to filter dev/test)")

    plot(df, os.path.join(OUT_DIR, "translation_fidelity.png"))


if __name__ == "__main__":
    main()
