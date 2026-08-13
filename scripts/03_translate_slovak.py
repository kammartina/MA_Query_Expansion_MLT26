"""
Translate the pooled English mMARCO passages and all queries into Slovak,
then build SK JSONL training and evaluation files.

Step 1 — Translation (this script):
    Translates the pooled collection subset and all query files, writing
    Slovak TSV equivalents to data/subsampled/sk_<model>/.  Original IDs are
    preserved so that the existing triples and qrels files remain valid
    for Slovak without any changes.

    Input:
        data/subsampled/en/english_collection.tsv     already filtered/subsampled by script 01;
                                                        exact size depends on script 01's parameters
                                                        (see data/subsampled/metadata.json)
        data/subsampled/en/english_queries.train.tsv  queries used in the subsampled triples
        data/subsampled/en/english_queries.dev.tsv    dev queries present in the subsampled qrels

    Output (per model, directory derived as f"sk_{model.replace('-', '_')}" --
    note periods in version numbers are NOT replaced, only hyphens):
        data/subsampled/sk_helsinki/     — Helsinki-NLP/opus-mt-en-sk
        data/subsampled/sk_nllb_1.3b/    — facebook/nllb-200-distilled-1.3B
        data/subsampled/sk_nllb_3.3b/    — facebook/nllb-200-3.3B
        data/subsampled/sk_madlad_7b/    — google/madlad400-7b-mt

Step 2 — JSONL construction (reuses functions from utils/data_utils.py):
    After translation, builds the SK training and evaluation JSONL files
    using the same logic as 02_prepare_dataset.py did for EN and DE.

    Output:
        data/processed/train_sk_<model_tag>.jsonl
        data/processed/dev_sk_<model_tag>.jsonl

Resumable: each TSV output file is written line-by-line.  If the script is
interrupted, re-running it reads already-translated IDs from the output file
and continues from where it left off — no translation work is lost.
Because passages are filtered (not every input line is translated), resume
is ID-based rather than line-number-based.

Progress is pushed to the Hugging Face dataset repo automatically during the
run (every --hf-push-every translated lines, if HF_REPO is set in .env) --
no separate manual upload step is needed afterward.

Usage:
    python scripts/03_translate_slovak.py [--model helsinki|nllb-1.3b|nllb-3.3b|madlad-7b]  (default: helsinki)
                                          [--batch-size N]      (default: 32)
                                          [--device cpu|cuda]   (default: cpu)
                                          [--max-lines N]        smoke-test: translate at most N lines per file
                                          [--max-train-rows N]   limit training triples when building the SK JSONL (default: all)
                                          [--hf-push-every N]    push to HF every N translated lines, 0 to disable (default: 1000)

    CUDA_VISIBLE_DEVICES=2 python scripts/03_translate_slovak.py --model nllb-1.3b --batch-size 64 --device cuda 2>&1 | tee -a logs/nllb.1.3b_translation.log
    CUDA_VISIBLE_DEVICES=2 python scripts/03_translate_slovak.py --model nllb-3.3b --batch-size 32 --device cuda 2>&1 | tee -a logs/nllb.3.3b_translation.log
"""

import argparse
import os
import sys

import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi
from tqdm import tqdm

load_dotenv()
HF_REPO = os.environ.get("HF_REPO")
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    MarianMTModel,
    MarianTokenizer,
)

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
# Paths
# ---------------------------------------------------------------------------

EN_DIR = os.path.join("data", "subsampled", "en")

# ---------------------------------------------------------------------------
# Model registry
# ---------------------------------------------------------------------------

MODELS = {
    "helsinki":    "Helsinki-NLP/opus-mt-en-sk",
    "nllb-1.3b":  "facebook/nllb-200-distilled-1.3B",
    "nllb-3.3b":  "facebook/nllb-200-3.3B",
    "madlad-7b":  "google/madlad400-7b-mt",
}

NLLB_SK_CODE = "slk_Latn"

# (source filename, progress-bar total)
# Totals are approximate upper bounds used only for the tqdm progress bar;
# actual line counts depend on subsampling parameters chosen in 01.
FILES = [
    ("english_collection.tsv",    None),
    ("english_queries.train.tsv", None),
    ("english_queries.dev.tsv",   None),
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
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype).to(device)
        self.model.eval()
        self.tgt_lang_id = self.tokenizer.convert_tokens_to_ids(NLLB_SK_CODE)

    def translate_batch(self, texts: list[str]) -> list[str]:
        tokens = self.tokenizer(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=1024,  # NLLB's actual encoder limit (was 512 → truncated long docs)
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **tokens,
                forced_bos_token_id=self.tgt_lang_id,
                max_new_tokens=1024,  # decoder budget independent of input length
                num_beams=4,          # beam search avoids source-copy and repetition artifacts
                early_stopping=True,
            )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)


class MADLADTranslator:
    """MADLAD-400-based translator (google/madlad400-*-mt).

    MADLAD uses a T5 architecture with a 4096-token context window, avoiding
    the 1024-token hard limit of NLLB.  Translation is triggered by prepending
    the target-language tag to the source text: "<2sk> {text}".
    """

    LANG_TAG = "<2sk>"

    def __init__(self, model_name: str, device: str, batch_size: int):
        self.device     = device
        self.batch_size = batch_size
        print(f"Loading '{model_name}' on {device} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        dtype = torch.float16 if device == "cuda" else torch.float32
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, dtype=dtype).to(device)
        self.model.eval()

    def translate_batch(self, texts: list[str]) -> list[str]:
        tagged = [f"{self.LANG_TAG} {t}" for t in texts]
        tokens = self.tokenizer(
            tagged,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=4096,
        ).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                **tokens,
                max_new_tokens=512,
                num_beams=4,
                early_stopping=True,
            )
        return self.tokenizer.batch_decode(output, skip_special_tokens=True)


def build_translator(model_key: str, device: str, batch_size: int):
    model_name = MODELS[model_key]
    if model_key == "helsinki":
        return HelsinkiTranslator(model_name, device, batch_size)
    elif model_key == "madlad-7b":
        return MADLADTranslator(model_name, device, batch_size)
    else:
        return NLLBTranslator(model_name, device, batch_size)


# ---------------------------------------------------------------------------
# Resumable, filterable TSV translation
# ---------------------------------------------------------------------------

def push_to_hf(local_path: str, hf_repo: str) -> None:
    repo_path = os.path.relpath(local_path, "data")  # data/subsampled/... → subsampled/...
    try:
        HfApi().upload_file(
            path_or_fileobj=local_path,
            path_in_repo=repo_path,
            repo_id=hf_repo,
            repo_type="dataset",
        )
        print(f"  [HF] Pushed {repo_path} to {hf_repo}")
    except Exception as e:
        print(f"  [HF] Push failed (will retry next interval): {e}")


def read_translated_ids(sk_path: str) -> set[str]:
    """Return the set of IDs already present in an (incomplete) output file."""
    translated: set[str] = set()
    with open(sk_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t", 1)
            if parts:
                translated.add(parts[0])
    return translated


def translate_tsv(
    en_path: str,
    sk_path: str,
    translator,
    allowed_ids: set[str] | None = None,
    max_lines: int | None = None,
    hf_repo: str | None = None,
    hf_push_every: int | None = None,
) -> None:
    """Translate en_path → sk_path, optionally filtering to allowed_ids.

    Parameters
    ----------
    en_path:     Source English TSV (id \\t text).
    sk_path:     Destination Slovak TSV (id \\t translated_text).
    translator:  HelsinkiTranslator or NLLBTranslator instance.
    allowed_ids: If provided, only lines whose ID is in this set are
                 translated.  Lines with other IDs are silently skipped.
                 Used for the collection file to translate only pooled passages.
                 Pass None to translate every line (used for query files).
    max_lines:   Translate at most this many lines.  Useful for smoke-testing.

    Resume behaviour
    ----------------
    When allowed_ids is provided the output line count no longer matches the
    input line count, so resume cannot use sequential line skipping.  Instead,
    the function reads the IDs already present in sk_path and skips them while
    streaming the input.  This adds one cheap O(n_done) read on resume but
    keeps the implementation correct for filtered files.
    """
    effective_total = len(allowed_ids) if allowed_ids is not None else None
    if max_lines is not None:
        effective_total = (
            min(effective_total, max_lines) if effective_total is not None
            else max_lines
        )

    # Determine what has already been translated (ID-based resume).
    already_translated: set[str] = set()
    if os.path.exists(sk_path):
        already_translated = read_translated_ids(sk_path)
        n_done = len(already_translated)
        if effective_total is not None and n_done >= effective_total:
            print(f"  Already complete ({n_done:,} lines). Skipping.")
            return
        if n_done:
            print(f"  Resuming: {n_done:,} IDs already translated.")

    lines_written = len(already_translated)
    lines_since_push = 0

    with open(en_path, encoding="utf-8") as fin, \
         open(sk_path, "a", encoding="utf-8") as fout, \
         tqdm(
             desc=f"  Translating {os.path.basename(en_path)}",
             unit="lines",
             initial=lines_written,
             total=effective_total,
         ) as pbar:

        batch_ids:   list[str] = []
        batch_texts: list[str] = []

        def flush() -> None:
            nonlocal lines_since_push
            if not batch_texts:
                return
            n = len(batch_texts)
            translated = translator.translate_batch(batch_texts)
            for tid, text in zip(batch_ids, translated):
                fout.write(f"{tid}\t{text}\n")
            fout.flush()
            pbar.update(n)
            lines_since_push += n
            if hf_repo and hf_push_every and lines_since_push >= hf_push_every:
                push_to_hf(sk_path, hf_repo)
                lines_since_push = 0
            batch_ids.clear()
            batch_texts.clear()

        for line in fin:
            if max_lines is not None and lines_written >= max_lines:
                break

            parts = line.rstrip("\n").split("\t", 1)
            if len(parts) < 2:
                continue
            pid, text = parts[0], parts[1]

            if allowed_ids is not None and pid not in allowed_ids:
                continue  # not in pool — skip
            if pid in already_translated:
                continue  # already done — skip (resume)

            batch_ids.append(pid)
            batch_texts.append(text)
            lines_written += 1

            if len(batch_texts) >= translator.batch_size:
                flush()

        flush()  # final partial batch

    print(f"  Done → {sk_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Translate pooled English mMARCO passages and all queries to Slovak, "
            "then build SK JSONL files."
        )
    )
    parser.add_argument(
        "--model",
        type=str,
        default="helsinki",
        choices=list(MODELS.keys()),
        help=(
            "Translation model to use. "
            "'helsinki' = Helsinki-NLP/opus-mt-en-sk, "
            "'nllb-1.3b' = facebook/nllb-200-distilled-1.3B, "
            "'nllb-3.3b' = facebook/nllb-200-3.3B, "
            "'madlad-7b' = google/madlad400-7b-mt (4096-token context). "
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
            "Translate at most N lines per file. "
            "Useful for a quick smoke-test before a full run (e.g. --max-lines 100)."
        ),
    )
    parser.add_argument(
        "--max-train-rows",
        type=int,
        default=None,
        help="Limit number of training triples when building SK JSONL (default: all).",
    )
    parser.add_argument(
        "--hf-push-every",
        type=int,
        default=1000,
        metavar="N",
        help="Push progress to Hugging Face every N translated lines (default: 1000). Set 0 to disable.",
    )
    args = parser.parse_args()

    # ------------------------------------------------------------------
    # Step 1 — Translate EN TSV files → SK TSV files
    # ------------------------------------------------------------------
    lang_tag    = f"sk_{args.model.replace('-', '_')}"
    lang_prefix = f"slovak_{args.model.replace('-', '_')}"

    sk_dir = os.path.join("data", "subsampled", lang_tag)
    os.makedirs(sk_dir, exist_ok=True)

    print(f"\nModel  : {MODELS[args.model]}")
    print(f"Output : {os.path.abspath(sk_dir)}/")
    if args.max_lines:
        print(f"*** SMOKE-TEST MODE: at most {args.max_lines:,} lines per file ***")

    translator = build_translator(args.model, args.device, args.batch_size)

    for en_file, _ in FILES:
        # Derive the SK filename from lang_prefix so it matches what data_utils expects,
        # e.g. english_collection.tsv → slovak_helsinki_collection.tsv
        sk_file = en_file.replace("english_", f"{lang_prefix}_")
        en_path = os.path.join(EN_DIR, en_file)
        sk_path = os.path.join(sk_dir, sk_file)

        print(f"\n{'='*60}")
        print(f" {en_file}  →  {sk_file}")
        print(f"{'='*60}")

        if not os.path.exists(en_path):
            print(f"  [SKIP] {en_path} not found.")
            continue

        # The collection is already filtered by 01_subsample_dataset.py,
        # so all files are translated in full (no ID filtering needed here).
        translate_tsv(
            en_path,
            sk_path,
            translator,
            allowed_ids=None,
            max_lines=args.max_lines,
            hf_repo=HF_REPO,
            hf_push_every=args.hf_push_every or None,
        )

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

    print(f"\n{'='*60}")
    print(f" Language: SK  ({args.model})")
    print(f"{'='*60}")
    build_train_jsonl(lang_tag, lang_prefix, triples, needed_pids)
    build_dev_jsonl(lang_tag, lang_prefix, qrels)

    print("\nDone.")


if __name__ == "__main__":
    from codecarbon import EmissionsTracker

    with EmissionsTracker(
        project_name="03_translate_slovak",
        output_dir="logs/",
        output_file="emissions.csv",
        log_level="warning",
    ):
        main()
