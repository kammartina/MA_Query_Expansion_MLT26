"""
Translate the full English mMARCO dataset into Slovak, then build SK JSONL files.

Step 1 — Translation (this script):
    Translates all three English TSV files and writes Slovak equivalents to
    data/raw/sk_<model>/, preserving original IDs so that the existing triples
    and qrels files remain valid for Slovak without any changes.

    Input:
        data/raw/en/english_collection.tsv        8.8 M passages
        data/raw/en/english_queries.train.tsv     808 K queries
        data/raw/en/english_queries.dev.tsv       101 K queries

    Output (per model):
        data/raw/sk_helsinki/   — Helsinki-NLP/opus-mt-en-sk
        data/raw/sk_nllb/       — facebook/nllb-200-distilled-<size>

Step 2 — JSONL construction (reuses functions from utils/data_utils.py):
    After translation, builds the SK training and evaluation JSONL files
    using the same logic as 01_prepare_dataset.py did for EN and DE.

    Output:
        data/processed/train_sk_<model>.jsonl
        data/processed/dev_sk_<model>.jsonl

Resumable: each TSV output file is written line-by-line. If the script is
interrupted, re-running it counts already-written lines and continues from
where it left off — no translation work is lost.

After this script completes, upload the SK TSV files to Hugging Face.

Usage:
    python scripts/02_translate_slovak.py [--model helsinki|nllb-600m|nllb-1.3b]
                                          [--batch-size 32] [--device cpu|cuda]
"""

import argparse
import os
import sys

import torch
from tqdm import tqdm
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    MarianMTModel,
    MarianTokenizer,
)

# Allow imports from the scripts/ directory when run from the project root.
sys.path.insert(0, os.path.dirname(__file__))

from utils.data_utils import (
    QRELS_DEV,
    TRIPLES,
    build_dev_jsonl,
    build_train_jsonl,
    read_qrels,
    read_triples,
)

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODELS = {
    "helsinki":  "Helsinki-NLP/opus-mt-en-sk",
    "nllb-600m": "facebook/nllb-200-distilled-600M",
    "nllb-1.3b": "facebook/nllb-200-distilled-1.3B",
}

# NLLB language code for Slovak (Latin script)
NLLB_SK_CODE = "slk_Latn"

EN_DIR = os.path.join("data", "raw", "en")

# (source filename, output filename, known line count for the progress bar)
FILES = [
    ("english_collection.tsv",    "slovak_collection.tsv",    8_841_823),
    ("english_queries.train.tsv", "slovak_queries.train.tsv",   808_731),
    ("english_queries.dev.tsv",   "slovak_queries.dev.tsv",     101_093),
]


# ---------------------------------------------------------------------------
# Translators
# ---------------------------------------------------------------------------

class HelsinkiTranslator:
    """MarianMT-based translator for Helsinki-NLP models."""

    def __init__(self, model_name: str, device: str, batch_size: int):
        self.device     = device
        self.batch_size = batch_size
        print(f"Loading '{model_name}' on {device} ...")
        self.tokenizer = MarianTokenizer.from_pretrained(model_name)
        self.model     = MarianMTModel.from_pretrained(model_name).to(device)
        self.model.eval()

    def translate_batch(self, texts: list[str]) -> list[str]:
        tokens = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(**tokens)
        return [self.tokenizer.decode(t, skip_special_tokens=True) for t in output]


class NLLBTranslator:
    """NLLB-based translator (facebook/nllb-200-*)."""

    def __init__(self, model_name: str, device: str, batch_size: int):
        self.device     = device
        self.batch_size = batch_size
        print(f"Loading '{model_name}' on {device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, src_lang="eng_Latn"
        )
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
        self.model.eval()
        self.tgt_lang_id = self.tokenizer.lang_code_to_id[NLLB_SK_CODE]

    def translate_batch(self, texts: list[str]) -> list[str]:
        tokens = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **tokens,
                forced_bos_token_id=self.tgt_lang_id,
                max_length=512,
            )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)


def build_translator(model_key: str, device: str, batch_size: int):
    model_name = MODELS[model_key]
    if model_key == "helsinki":
        return HelsinkiTranslator(model_name, device, batch_size)
    else:
        return NLLBTranslator(model_name, device, batch_size)


# ---------------------------------------------------------------------------
# Resumable TSV translation
# ---------------------------------------------------------------------------

def count_lines(path: str) -> int:
    """Count lines in an existing file without loading it into memory."""
    count = 0
    with open(path, encoding="utf-8") as f:
        for _ in f:
            count += 1
    return count


def translate_tsv(
    en_path: str,
    sk_path: str,
    total_lines: int,
    translator,
    max_lines: int | None = None,
) -> None:
    """Translate en_path → sk_path, resuming from the last completed line.

    Output format matches the input: original_id \\t translated_text

    If max_lines is set, only that many lines are translated (useful for
    smoke-testing the pipeline before committing to a full run).
    """
    effective_total = min(total_lines, max_lines) if max_lines else total_lines

    already_done = 0
    if os.path.exists(sk_path):
        already_done = count_lines(sk_path)
        if already_done >= effective_total:
            print(f"  Already complete ({already_done:,} lines). Skipping.")
            return
        print(f"  Resuming from line {already_done:,} of {effective_total:,}.")

    with open(en_path, encoding="utf-8") as fin, \
         open(sk_path, "a", encoding="utf-8") as fout:

        for _ in range(already_done):
            next(fin)

        batch_ids:   list[str] = []
        batch_texts: list[str] = []

        def flush() -> None:
            if not batch_texts:
                return
            translated = translator.translate_batch(batch_texts)
            for tid, text in zip(batch_ids, translated):
                fout.write(f"{tid}\t{text}\n")
            fout.flush()
            batch_ids.clear()
            batch_texts.clear()

        lines_written = already_done
        for line in tqdm(
            fin,
            desc=f"  Translating {os.path.basename(en_path)}",
            unit="lines",
            initial=already_done,
            total=effective_total,
        ):
            if max_lines and lines_written >= max_lines:
                break
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 2:
                continue
            batch_ids.append(parts[0])
            batch_texts.append(parts[1])
            lines_written += 1

            if len(batch_texts) >= translator.batch_size:
                flush()

        flush()  # handle the last partial batch

    print(f"  Done → {sk_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Translate full English mMARCO dataset to Slovak, then build SK JSONL."
    )
    parser.add_argument(
        "--model",
        type=str,
        default="helsinki",
        choices=list(MODELS.keys()),
        help=(
            "Translation model to use. "
            "'helsinki' = Helsinki-NLP/opus-mt-en-sk, "
            "'nllb-600m' = facebook/nllb-200-distilled-600M, "
            "'nllb-1.3b' = facebook/nllb-200-distilled-1.3B. "
            "(default: helsinki)"
        ),
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Number of texts per translation batch (default: 32).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Torch device for the translation model (default: cpu).",
    )
    parser.add_argument(
        "--max-lines",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Translate only the first N lines of each file. "
            "Useful for a quick smoke-test before a full run (e.g. --max-lines 100)."
        ),
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Limit number of training triples when building SK JSONL (default: all ~39.8 M).",
    )
    args = parser.parse_args()

    # Model-specific output directory, e.g. data/raw/sk_helsinki/ or data/raw/sk_nllb_600m/
    sk_dir = os.path.join("data", "raw", f"sk_{args.model.replace('-', '_')}")
    os.makedirs(sk_dir, exist_ok=True)

    print(f"Model   : {MODELS[args.model]}")
    print(f"Output  : {os.path.abspath(sk_dir)}/")
    if args.max_lines:
        print(f"*** SMOKE-TEST MODE: translating only the first {args.max_lines:,} lines per file ***")

    # ------------------------------------------------------------------
    # Step 1 — Translate EN TSV files → SK TSV files
    # ------------------------------------------------------------------
    translator = build_translator(args.model, args.device, args.batch_size)

    for en_file, sk_file, total in FILES:
        en_path = os.path.join(EN_DIR, en_file)
        sk_path = os.path.join(sk_dir, sk_file)

        print(f"\n{'='*60}")
        print(f" {en_file}  →  {sk_file}")
        print(f"{'='*60}")

        if not os.path.exists(en_path):
            print(f"  [SKIP] {en_path} not found.")
            continue

        translate_tsv(en_path, sk_path, total, translator, max_lines=args.max_lines)

    print(f"\nTranslation complete. Slovak TSV files are in: {os.path.abspath(sk_dir)}/")
    print("Remember to upload them to Hugging Face before continuing.\n")

    # ------------------------------------------------------------------
    # Step 2 — Build SK JSONL files using shared data_utils functions
    # ------------------------------------------------------------------
    print("Building SK JSONL files ...")

    print("\nReading triples ...")
    triples, _, needed_pids = read_triples(TRIPLES, args.max_train_rows)

    print("\nReading dev qrels ...")
    qrels = read_qrels(QRELS_DEV)
    print(f"  {len(qrels):,} dev queries with relevance labels.")

    # Language tag includes the model variant so both runs can coexist in
    # data/processed/, e.g. train_sk_helsinki.jsonl / train_sk_nllb_600m.jsonl
    lang_tag    = f"sk_{args.model.replace('-', '_')}"
    lang_prefix = f"slovak_{args.model.replace('-', '_')}"

    print(f"\n{'='*60}")
    print(f" Language: SK  ({args.model})")
    print(f"{'='*60}")
    build_train_jsonl(lang_tag, lang_prefix, triples, needed_pids)
    build_dev_jsonl(lang_tag, lang_prefix, qrels)

    print("\nDone.")


if __name__ == "__main__":
    main()
