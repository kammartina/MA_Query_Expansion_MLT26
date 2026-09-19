"""
Compare the keyword lists produced by prompt versions v1/v2/v3 on two measures
that do not require human judgement (PROJECT_PIPELINE.md Sec 5.1, script 06).

Measured on the 100-query smoke-test window per language, for each prompt version:

  Specificity  -- mean IDF of a keyword's tokens, where IDF comes from
                  sklearn's TfidfVectorizer fitted on that language's passage
                  collection. A low value means the keyword occurs in a large
                  share of passages ("geography") and so narrows a search very
                  little; a high value means it occurs in few ("vexillology").
  OOV rate     -- share of keyword tokens absent from the passage collection.
                  Such tokens can never match a passage, so they are dead
                  weight regardless of how specific they look; misspellings and
                  invented terms land here.

The two are reported separately: an unseen token would otherwise score as
maximally specific, which would reward exactly the misspellings this is meant
to surface.

IDF is a property of the collection, so it is fitted on every passage in
train_{lang}.jsonl (positives + negatives, deduplicated by passage id), not on
the 100-query window being scored. Each language is fitted separately, since
term frequencies are not comparable across languages.

Input:
    data/processed/train_{lang}.jsonl                            (script 02/03)
    data/keywords/keywords_{lang}_{model}.jsonl                  (script 06, prompt v1)
    data/keywords/keywords_{lang}_{model}_promptv{2,3}.jsonl     (script 06, prompt v2/v3)

Output (written next to this script):
    prompt_eda/analyze_keywords_statistically/keyword_specificity.csv   -- per-keyword measurements, long format
    prompt_eda/analyze_keywords_statistically/keyword_specificity.png   -- specificity distribution + OOV rate, per language
    Summary table is printed to stdout.

Usage:
    python prompt_eda/analyze_keywords_statistically/analyze_keyword_specificity.py 2>&1 | tee logs/keyword_specificity.log

    All implemented arguments:
        --langs     en de sk   languages to analyse, default: all three
        --limit     N          keyword rows scored per language/version, default: 100
        --model     NAME       keyword-generation model, default: eurollm-9b-instruct-2512
"""

import argparse
import json
import os

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(SCRIPT_DIR))   # prompt_eda/<subfolder>/ -> repo root
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
KEYWORDS_DIR = os.path.join(ROOT, "data", "keywords")
OUT_DIR = SCRIPT_DIR

TRAIN_FILES = {
    "en": "train_en.jsonl",
    "de": "train_de.jsonl",
    "sk": "train_sk_madlad_7b.jsonl",
}

# Categorical slots 1-3 of the validated palette; these three clear the
# all-pairs colour-vision gates, so three prompt versions is the cap here.
VERSION_COLOURS = {"v1": "#2a78d6", "v2": "#eb6834", "v3": "#1baf7a"}
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#898781", "#e1e0d9", "#fcfcfb"


def keyword_path(lang: str, model: str, version: str) -> str:
    suffix = "" if version == "v1" else f"_prompt{version}"
    return os.path.join(KEYWORDS_DIR, f"keywords_{lang}_{model}{suffix}.jsonl")


def load_passages(lang: str) -> list[str]:
    """Every distinct passage in the language's training file, positives and negatives."""
    path = os.path.join(PROCESSED_DIR, TRAIN_FILES[lang])
    by_id: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            pos = row["positive_passage"]
            by_id[pos["id"]] = pos["text"]
            for neg in row["negative_passages"]:
                by_id[neg["id"]] = neg["text"]
    return list(by_id.values())


def load_keywords(lang: str, model: str, version: str, limit: int) -> list[tuple[str, str]]:
    """Return [(query_id, keyword)] for the first `limit` rows."""
    out = []
    with open(keyword_path(lang, model, version), encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            row = json.loads(line)
            out.extend((row["query_id"], kw) for kw in row["keywords"])
    return out


def score_language(lang: str, model: str, limit: int) -> pd.DataFrame:
    passages = load_passages(lang)
    print(f"[{lang.upper()}] fitting TfidfVectorizer on {len(passages):,} distinct passages ...")

    vectorizer = TfidfVectorizer()
    vectorizer.fit(passages)
    analyzer = vectorizer.build_analyzer()
    idf = dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_))
    print(f"[{lang.upper()}] vocabulary: {len(idf):,} terms")

    records = []
    for version in VERSION_COLOURS:
        for qid, keyword in load_keywords(lang, model, version, limit):
            # Same analyzer as the corpus, so keyword tokens and vocabulary agree.
            tokens = analyzer(keyword)
            known = [idf[t] for t in tokens if t in idf]
            records.append({
                "language": lang.upper(),
                "version": version,
                "query_id": qid,
                "keyword": keyword,
                "n_tokens": len(tokens),
                "n_oov": len(tokens) - len(known),
                "mean_idf": sum(known) / len(known) if known else None,
            })
    return pd.DataFrame(records)


def summarise(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby(["language", "version"])
    summary = grouped.agg(
        keywords=("keyword", "size"),
        kw_per_query=("query_id", lambda s: s.size / s.nunique()),
        median_idf=("mean_idf", "median"),
        mean_idf=("mean_idf", "mean"),
    )
    # OOV is a token-level rate, so it is summed over tokens rather than averaged over keywords.
    summary["oov_rate_pct"] = grouped.apply(
        lambda g: 100 * g["n_oov"].sum() / g["n_tokens"].sum(), include_groups=False
    )
    return summary.round(2).reset_index()


def plot(df: pd.DataFrame, summary: pd.DataFrame, out_path: str) -> None:
    sns.set_theme(style="whitegrid", rc={
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "grid.color": GRID, "axes.edgecolor": GRID, "axes.labelcolor": INK,
        "text.color": INK, "xtick.color": MUTED, "ytick.color": MUTED,
        "font.family": "sans-serif", "axes.grid.axis": "y",
    })
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.45, 1]})
    order = list(VERSION_COLOURS)

    sns.boxplot(
        data=df.dropna(subset=["mean_idf"]), x="language", y="mean_idf", hue="version",
        order=sorted(df["language"].unique()), hue_order=order, palette=VERSION_COLOURS,
        linewidth=1.2, fliersize=2, width=0.7, ax=axes[0],
    )
    axes[0].set_title("Keyword specificity", loc="left", fontsize=13, color=INK, pad=10)
    axes[0].set_xlabel("")
    axes[0].set_ylabel("mean IDF of keyword tokens  (higher = narrows the search more)",
                       fontsize=9, color="#52514e")

    sns.barplot(
        data=summary, x="language", y="oov_rate_pct", hue="version",
        order=sorted(summary["language"].unique()), hue_order=order, palette=VERSION_COLOURS,
        width=0.7, ax=axes[1],
    )
    for container in axes[1].containers:
        axes[1].bar_label(container, fmt="%.1f", fontsize=8, color="#52514e", padding=2)
    axes[1].set_title("Tokens absent from the passage collection", loc="left",
                      fontsize=13, color=INK, pad=10)
    axes[1].set_xlabel("")
    axes[1].set_ylabel("% of keyword tokens  (lower is better)", fontsize=9, color="#52514e")

    axes[0].legend_.remove()
    handles, labels = axes[1].get_legend_handles_labels()
    axes[1].legend_.remove()
    fig.legend(handles, labels, loc="upper right", ncol=3, frameon=False,
               bbox_to_anchor=(0.99, 1.0), fontsize=10)
    fig.suptitle("Keyword quality by prompt version, 100-query smoke test",
                 x=0.011, ha="left", fontsize=15, color=INK)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=200, facecolor=SURFACE)
    print(f"\nWrote {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Compare prompt versions v1/v2/v3 by keyword specificity and OOV rate.")
    parser.add_argument("--langs", nargs="+", default=list(TRAIN_FILES), choices=list(TRAIN_FILES))
    parser.add_argument("--limit", type=int, default=100, help="Keyword rows scored per language/version (default: 100).")
    parser.add_argument("--model", default="eurollm-9b-instruct-2512")
    args = parser.parse_args()

    df = pd.concat([score_language(l, args.model, args.limit) for l in args.langs], ignore_index=True)
    summary = summarise(df)

    print("\n" + "=" * 78)
    print(summary.to_string(index=False))
    print("=" * 78)

    csv_path = os.path.join(OUT_DIR, "keyword_specificity.csv")
    df.to_csv(csv_path, index=False)
    print(f"\nWrote {csv_path}")
    plot(df, summary, os.path.join(OUT_DIR, "keyword_specificity.png"))


if __name__ == "__main__":
    main()
