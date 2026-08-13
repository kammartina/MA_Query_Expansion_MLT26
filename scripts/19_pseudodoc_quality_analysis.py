
"""
Pseudo-document quality analysis -- single-annotator self-review (PROJECT_PIPELINE.md §15.2).

Analog of scripts/08_keyword_quality_analysis.py, drastically simplified:
one annotator scored one, already-fixed generation model
(EuroLLM-9B-Instruct-2512, per script 17 -- not a comparison). Unlike
script 08, there is no inter-annotator agreement (Krippendorff's alpha
needs >=2 raters) and no cross-model significance testing (Wilcoxon/FDR) --
nothing to compare against. This is a quality check on a small,
disclosed sample (the same first 20 queries in each of EN/DE/SK, per
script 18) before scaling to the full 45,887-query generation run, not a
substitute for the keyword pipeline's 2-human-annotator + 1-LLM-judge study.

Reports descriptive statistics per dimension and flags every row scoring
<= 2 on any dimension as a citable example of a specific failure mode --
e.g. "X/20 inspected pseudo-documents were flagged for a factual-accuracy
score <= 2" -- rather than an unquantified "looked fine" (see the §15.2
discussion on defending a small-sample manual check).

Expected input files (annotation/pseudodoc_quality/completed/):
    {en,de,sk}_pseudodocs_annotated.csv
Semicolon-delimited (not comma) -- matches the Excel export used for annotation.
Each file must have columns:
    query_id, query, pseudo_document,
    semantic_relevance, expansion_quality, linguistic_appropriateness, factual_accuracy

Output:
    annotation/pseudodoc_quality/results/pseudodoc_quality_report.txt

Usage:
    python scripts/19_pseudodoc_quality_analysis.py
    python scripts/19_pseudodoc_quality_analysis.py --lang en

    All implemented arguments:
        --lang  en|de|sk   only analyze this language, default: all three
"""

import argparse
import os

import pandas as pd

ROOT      = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
COMPLETED = os.path.join(ROOT, "annotation", "pseudodoc_quality", "completed")
RESULTS   = os.path.join(ROOT, "annotation", "pseudodoc_quality", "results")

LANGUAGES  = ["en", "de", "sk"]
DIMENSIONS = [
    "semantic_relevance",
    "expansion_quality",
    "linguistic_appropriateness",
    "factual_accuracy",
]
FLAG_THRESHOLD = 2  # score <= this on any dimension gets flagged as a citable issue


# ---------------------------------------------------------------------------
# Output helpers
# ---------------------------------------------------------------------------

_log_lines: list[str] = []


def tprint(*args) -> None:
    """Print to stdout and accumulate for the text report."""
    line = " ".join(str(a) for a in args)
    print(line)
    _log_lines.append(line)


def section(title: str) -> None:
    tprint(f"\n{'='*65}")
    tprint(f"  {title}")
    tprint(f"{'='*65}")


def save_text_report(path: str) -> None:
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(_log_lines) + "\n")


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def get_completed_path(lang: str) -> str:
    return os.path.join(COMPLETED, f"{lang}_pseudodocs_annotated.csv")


def load_completed(lang: str) -> "pd.DataFrame | None":
    path = get_completed_path(lang)
    if not os.path.exists(path):
        tprint(f"  [!] {lang}: no completed file at {os.path.relpath(path, ROOT)} -- skipping.")
        return None
    df = pd.read_csv(path, sep=";")
    missing = [c for c in ["query_id", "query", "pseudo_document"] + DIMENSIONS if c not in df.columns]
    if missing:
        tprint(f"  [!] {lang}: missing columns {missing} -- skipping.")
        return None
    for dim in DIMENSIONS:
        df[dim] = pd.to_numeric(df[dim], errors="coerce")
    df = df.dropna(subset=DIMENSIONS, how="all")
    if df.empty:
        tprint(f"  [!] {lang}: no valid scores found -- skipping.")
        return None
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze completed pseudo-document quality self-review CSVs.")
    parser.add_argument("--lang", choices=LANGUAGES, default=None, help="Only analyze this language (default: all three).")
    args = parser.parse_args()

    languages = [args.lang] if args.lang else LANGUAGES
    os.makedirs(RESULTS, exist_ok=True)
    report_path = os.path.join(RESULTS, "pseudodoc_quality_report.txt")

    section("Pseudo-Document Quality: Single-Annotator Self-Review")
    tprint(
        "Goal: a go/no-go quality gate on EuroLLM-9B-Instruct-2512's pseudo-document\n"
        "generation (script 17) before scaling to the full 45,887-query run per\n"
        "language -- NOT a model comparison (only one generation model is used,\n"
        "reused from the keyword pipeline; see script 17's docstring) and NOT a\n"
        "substitute for the keyword pipeline's 2-human-annotator + 1-LLM-judge\n"
        "study (scripts 07/08).\n"
        "This is a single-reviewer sanity check on a small, disclosed sample --\n"
        "that asymmetry is deliberate (PROJECT_PIPELINE.md §15.2) and should be\n"
        "stated as a limitation in the write-up, not presented as equivalent rigor."
    )

    all_frames: dict[str, pd.DataFrame] = {}
    for lang in languages:
        df = load_completed(lang)
        if df is not None:
            all_frames[lang] = df

    if not all_frames:
        tprint(f"\n[ERROR] No completed annotation files found in:\n  {COMPLETED}")
        save_text_report(report_path)
        return

    # ------------------------------------------------------------------
    # Descriptive statistics
    # ------------------------------------------------------------------
    section("Descriptive Statistics")
    header = f"  {'Language':<10}  {'Dimension':<28}  {'N':>4}  {'Mean':>6}  {'Std':>6}  {'Median':>6}"
    tprint(header)
    tprint(f"  {'-'*66}")
    for lang, df in all_frames.items():
        for dim in DIMENSIONS:
            col = df[dim].dropna()
            tprint(
                f"  {lang.upper():<10}  {dim:<28}  {len(col):>4}  "
                f"{col.mean():>6.3f}  {col.std():>6.3f}  {col.median():>6.1f}"
            )
        composite = df[DIMENSIONS].mean(axis=1)
        tprint(
            f"  {lang.upper():<10}  {'[composite]':<28}  {len(composite):>4}  "
            f"{composite.mean():>6.3f}  {composite.std():>6.3f}  {composite.median():>6.1f}"
        )

    if len(all_frames) > 1:
        tprint("\n  Composite mean by language (mean of the 4 dimensions):")
        for lang, df in all_frames.items():
            composite = df[DIMENSIONS].mean(axis=1)
            tprint(f"    {lang.upper():<6}  n={len(composite):>3}  composite mean = {composite.mean():.3f}")

    # ------------------------------------------------------------------
    # Flagged examples -- the citable evidence this small-sample check
    # relies on (§15.2): quantified counts, not an unquantified "looked fine".
    # ------------------------------------------------------------------
    section(f"Flagged Examples (any dimension score <= {FLAG_THRESHOLD})")
    tprint(
        "Kept as citable evidence for the write-up -- e.g. 'X/N inspected\n"
        "pseudo-documents were flagged for a factual-accuracy score <= 2'\n"
        "rather than an unquantified 'looked fine'."
    )
    total_flagged = 0
    for lang, df in all_frames.items():
        flagged = df[(df[DIMENSIONS] <= FLAG_THRESHOLD).any(axis=1)]
        total_flagged += len(flagged)
        tprint(f"\n  [{lang.upper()}] {len(flagged)}/{len(df)} flagged")
        for _, row in flagged.iterrows():
            issues = [
                f"{dim}={int(row[dim])}" for dim in DIMENSIONS
                if pd.notna(row[dim]) and row[dim] <= FLAG_THRESHOLD
            ]
            tprint(f"    query_id={row['query_id']}  {', '.join(issues)}")
            note = row.get("notes", "")
            if isinstance(note, str) and note.strip():
                tprint(f"      note: {note.strip()}")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    section("Summary")
    n_total = sum(len(df) for df in all_frames.values())
    tprint(f"  Inspected {n_total} pseudo-document(s) across {len(all_frames)} language(s); {total_flagged} flagged.")
    tprint(
        "  Use this as a go/no-go signal for scaling script 17 to the full run --\n"
        "  a high flag rate on factual_accuracy or linguistic_appropriateness\n"
        "  specifically may warrant revisiting the prompt (script 17) before\n"
        "  committing to the full 45,887-query generation per language."
    )

    save_text_report(report_path)
    tprint(f"\nText report -> {os.path.relpath(report_path, ROOT)}")
    tprint("\nDone.\n")


if __name__ == "__main__":
    main()
