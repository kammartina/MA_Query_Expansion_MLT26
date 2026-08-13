
"""
Generate topic keywords for mMARCO training queries using an LLM.

Nearly all registered models are instruction-tuned, but one, eurollm-9b-base,
is a non-instruct base model with no chat template -- it is routed through a
different prompt path (build_prompt falls back to a plain completion ending
in "Keywords:" for it, via _BASE_MODELS) rather than a system/user chat prompt.

Keywords are generated in the same language as the query (EN→EN, DE→DE, SK→SK).
Each unique training query gets a list of 5–10 keywords that a relevant document
would contain. This is a one-time offline operation; results are stored as JSONL.

Input:
    data/processed/train_en.jsonl             (EN)
    data/processed/train_de.jsonl             (DE)
    data/processed/train_sk_madlad_7b.jsonl   (SK)

Output:
    data/keywords/keywords_{lang}_{model}.jsonl
    Each line: {"query_id": ..., "query": ..., "language": ..., "keywords": [...]}

Resumable: on startup, already-completed query_ids are read from the output file
and skipped.  The output file is written line-by-line so an interrupted run loses
at most one batch.

Usage:
    python scripts/06_generate_keywords.py --lang en --model eurollm-9b-instruct-2512
    python scripts/06_generate_keywords.py --lang de --model qwen3-14b --max-queries 100   # smoke test
    python scripts/06_generate_keywords.py --lang sk --model qwen3-14b-sk --device cpu

    All implemented arguments:
        --lang           en|de|sk                          required
        --model          see MODELS registry / --help       required
        --device         cpu|cuda                           default: cuda
        --batch-size     N                                  default: 8
        --max-queries    N                                  smoke-test: process at most N queries
        --hf-push-every  N                                  push to HF every N generated queries, 0 to disable (default: 1000)
"""

import argparse
import json
import os
import sys
import time

import torch
from dotenv import load_dotenv
from huggingface_hub import HfApi
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

load_dotenv()
HF_REPO = os.environ.get("HF_REPO")

# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------

MODELS = {
    "mistral-7b":               "mistralai/Mistral-7B-Instruct-v0.3",
    "eurollm-9b-instruct":      "utter-project/EuroLLM-9B-Instruct",
    "eurollm-9b-instruct-2512": "utter-project/EuroLLM-9B-Instruct-2512",
    "eurollm-9b-base":          "utter-project/EuroLLM-9B",
    "qwen3-8b":                 "Qwen/Qwen3-8B",
    "qwen3-14b":                "Qwen/Qwen3-14B",
    "qwen3-14b-sk":             "slovak-nlp/Qwen3-14B-sk",
    "qwen3-30b-a3b":            "Qwen/Qwen3-30B-A3B-Instruct-2507",
    "qwen3.6-35b-a3b-fp8":      "Qwen/Qwen3.6-35B-A3B-FP8",
}

# Models that require thinking mode disabled via apply_chat_template
_NO_THINK_MODELS = {"qwen3-8b", "qwen3-14b", "qwen3-14b-sk", "qwen3.6-35b-a3b-fp8"}

# Base (non-instruct) models with no chat template: prompted as plain completions
_BASE_MODELS = {"eurollm-9b-base"}

# Models too large to fit on a single GPU: dispatched across all visible GPUs
# qwen3.6-35b-a3b-fp8 needs this too: A100s (compute capability 8.0) can't run
# FP8 natively (needs >= 8.9, e.g. H100/4090), so transformers dequantizes it to
# bf16 on load (~70GB), which doesn't fit in a single 80GB card's free memory
# alongside another job.
_MULTI_GPU_MODELS = {"qwen3-30b-a3b", "qwen3.6-35b-a3b-fp8"}


def get_input_path(lang: str) -> str:
    if lang == "sk":
        return os.path.join("data", "processed", "train_sk_madlad_7b.jsonl")
    return os.path.join("data", "processed", f"train_{lang}.jsonl")


def get_output_path(lang: str, model_key: str) -> str:
    out_dir = os.path.join("data", "keywords")
    os.makedirs(out_dir, exist_ok=True)
    return os.path.join(out_dir, f"keywords_{lang}_{model_key}.jsonl")


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT = (
    "You are a search assistant specialised in information retrieval. "
    "Your responses consist solely of comma-separated keyword lists — "
    "no explanations, no numbering, no extra text."
)

USER_TEMPLATE = (
    "Generate between 5 and 10 keywords (no more than 10, no fewer than 5) that a highly relevant document would contain for the following search query. "
    "Include synonyms and key phrases. "
    "Do NOT repeat the keywords. "
    "Output the keywords in {language} ONLY. "
    "Output ONLY the keywords separated by commas.\n\n"
    "Query: {query}"
)


LANGUAGE_NAMES = {"en": "English", "de": "German", "sk": "Slovak"}


def build_prompt(query: str, lang: str, tokenizer, model_key: str = "") -> str:
    """Format the query as a chat prompt using the model's template.

    Falls back to merging the system prompt into the user turn for models
    that do not support the system role. Base (non-instruct) models have no
    chat template at all, so they get a plain completion-style prompt ending
    in "Keywords:" to prime the continuation.
    """
    user_content = USER_TEMPLATE.format(query=query, language=LANGUAGE_NAMES[lang])
    if model_key in _BASE_MODELS:
        return f"{SYSTEM_PROMPT}\n\n{user_content}\nKeywords:"
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": user_content},
    ]
    extra_kwargs = {"enable_thinking": False} if model_key in _NO_THINK_MODELS else {}
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **extra_kwargs
        )
    except Exception:
        messages_fallback = [
            {"role": "user", "content": f"{SYSTEM_PROMPT}\n\n{user_content}"}
        ]
        return tokenizer.apply_chat_template(
            messages_fallback, tokenize=False, add_generation_prompt=True, **extra_kwargs
        )


# ---------------------------------------------------------------------------
# Output parsing
# ---------------------------------------------------------------------------

_STRIP_PREFIXES = (
    "Keywords:", "keywords:",
    "Key terms:", "key terms:",
    "Schlüsselwörter:", "schlüsselwörter:",
    "Kľúčové slová:", "kľúčové slová:",
)


def parse_keywords(raw: str, truncated: bool = False) -> list[str]:
    """Return a clean list of keywords from raw model output.

    Strips common preambles some models prepend, takes only the first line
    (discarding any follow-up explanation), then splits on commas.
    If the output was cut off at max_new_tokens, the last entry is dropped
    because it may be a partial keyword.
    """
    text = raw.strip()
    lines = text.splitlines()
    keyword_line = ""
    for line in lines:
        candidate = line.strip()
        for prefix in _STRIP_PREFIXES:
            if candidate.lower().startswith(prefix.lower()):
                candidate = candidate[len(prefix):].strip()
                break
        if "," in candidate:
            keyword_line = candidate
            break
    if not keyword_line:
        keyword_line = lines[0].strip() if lines else ""
        for prefix in _STRIP_PREFIXES:
            if keyword_line.lower().startswith(prefix.lower()):
                keyword_line = keyword_line[len(prefix):].strip()
                break
    keywords = [kw.strip(" .,;:-–").lower() for kw in keyword_line.split(",")]
    keywords = [kw for kw in keywords if kw]
    if truncated and keywords:
        keywords = keywords[:-1]
    seen: set[str] = set()
    keywords = [kw for kw in keywords if not (kw in seen or seen.add(kw))]
    return keywords[:10]


# ---------------------------------------------------------------------------
# Hugging Face push
# ---------------------------------------------------------------------------

def push_to_hf(local_path: str, hf_repo: str) -> None:
    repo_path = os.path.relpath(local_path, "data")  # data/keywords/... → keywords/...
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


# ---------------------------------------------------------------------------
# Resume helpers
# ---------------------------------------------------------------------------

def read_completed_ids(output_path: str) -> set[str]:
    """Return the set of query_ids already present in the output file."""
    completed: set[str] = set()
    if not os.path.exists(output_path):
        return completed
    with open(output_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                completed.add(json.loads(line)["query_id"])
            except (json.JSONDecodeError, KeyError):
                pass
    return completed


# ---------------------------------------------------------------------------
# Query loading
# ---------------------------------------------------------------------------

def load_unique_queries(input_path: str) -> list[tuple[str, str]]:
    """Return [(query_id, query_text)] with duplicates removed (first occurrence kept).

    Training JSONL files contain one triplet per line, so the same query_id
    appears multiple times.  Keywords need to be generated only once per query.
    """
    seen: set[str] = set()
    queries: list[tuple[str, str]] = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            qid = item["query_id"]
            if qid not in seen:
                seen.add(qid)
                queries.append((qid, item["query"]))
    return queries


# ---------------------------------------------------------------------------
# Batch generation
# ---------------------------------------------------------------------------

def generate_batch(
    prompts: list[str],
    model,
    tokenizer,
    device: "str | torch.device",
    max_new_tokens: int = 80,
) -> tuple[list[str], list[bool]]:
    """Run greedy decoding on a batch of prompts.

    Returns (decoded_texts, truncated_flags) where truncated_flags[i] is True
    if generation hit max_new_tokens without emitting an EOS token.
    """
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=1024,
    ).to(device)

    prompt_len = inputs["input_ids"].shape[1]

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            no_repeat_ngram_size=3,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_ids = output_ids[:, prompt_len:]
    eos_id = tokenizer.eos_token_id
    truncated = [
        int(new_ids[i, -1]) != eos_id and new_ids.shape[1] == max_new_tokens
        for i in range(new_ids.shape[0])
    ]
    return tokenizer.batch_decode(new_ids, skip_special_tokens=True), truncated


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description=(
            "Generate topic keywords for mMARCO training queries using an LLM "
            "(instruction-tuned for nearly all registered models; eurollm-9b-base "
            "is a non-instruct exception, see module docstring).  Keywords are "
            "produced in the same language as each query and stored as a JSONL keyword map."
        )
    )
    parser.add_argument(
        "--lang",
        required=True,
        choices=["en", "de", "sk"],
        help="Language of the queries to process.",
    )
    parser.add_argument(
        "--model",
        required=True,
        choices=list(MODELS.keys()),
        help=(
            "'mistral-7b' = mistralai/Mistral-7B-Instruct-v0.3, "
            "'eurollm-9b-instruct' = utter-project/EuroLLM-9B-Instruct, "
            "'eurollm-9b-base' = utter-project/EuroLLM-9B (gated, no chat template), "
            "'qwen3-8b' = Qwen/Qwen3-8B (EN/DE), "
            "'qwen3-14b' = Qwen/Qwen3-14B (EN/DE), "
            "'qwen3-14b-sk' = slovak-nlp/Qwen3-14B-sk (SK), "
            "'qwen3-30b-a3b' = Qwen/Qwen3-30B-A3B-Instruct-2507 (MoE, multi-GPU, no thinking mode), "
            "'qwen3.6-35b-a3b-fp8' = Qwen/Qwen3.6-35B-A3B-FP8 (MoE, dequantizes to bf16 on A100, multi-GPU, thinking mode disabled), "
            "'eurollm-9b-instruct-2512' = utter-project/EuroLLM-9B-Instruct-2512 (revamped post-training, 32K context)."
        ),
    )
    parser.add_argument(
        "--device",
        default="cuda",
        choices=["cpu", "cuda"],
        help="Torch device (default: cuda).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Number of queries per generation batch (default: 8).",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Process at most N queries.  "
            "Use for smoke-testing before a full run (e.g. --max-queries 100)."
        ),
    )
    parser.add_argument(
        "--hf-push-every",
        type=int,
        default=1000,
        metavar="N",
        help="Push progress to Hugging Face every N generated queries (default: 1000). Set 0 to disable.",
    )
    args = parser.parse_args()

    input_path  = get_input_path(args.lang)
    output_path = get_output_path(args.lang, args.model)
    model_name  = MODELS[args.model]

    if not os.path.exists(input_path):
        print(f"[ERROR] Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    # ------------------------------------------------------------------
    # Load queries, apply resume and limit
    # ------------------------------------------------------------------
    print(f"Loading queries from {input_path} ...")
    all_queries = load_unique_queries(input_path)
    print(f"  {len(all_queries):,} unique queries found.")

    completed_ids = read_completed_ids(output_path)
    if completed_ids:
        print(f"  Resuming: {len(completed_ids):,} queries already completed.")

    pending = [(qid, q) for qid, q in all_queries if qid not in completed_ids]

    if args.max_queries is not None:
        pending = pending[: args.max_queries]
        print(f"  *** SMOKE-TEST MODE: processing at most {args.max_queries} queries ***")

    if not pending:
        print("Nothing to do.")
        return

    print(f"  Queries to generate: {len(pending):,}")

    # ------------------------------------------------------------------
    # Load model and tokenizer
    # ------------------------------------------------------------------
    device_map = "auto" if args.model in _MULTI_GPU_MODELS else args.device
    print(f"\nLoading '{model_name}' (device_map={device_map!r}) ...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # "auto" loads each checkpoint in its own native dtype (e.g. bfloat16 for
    # Qwen3/MoE models) instead of forcing float16, which can overflow in
    # MoE routing and produce degenerate (empty/garbage) generations.
    dtype = "auto" if args.device == "cuda" else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=dtype,
        device_map=device_map,
    )
    model.eval()
    gen_device = model.device
    print(f"  Model loaded (generation device: {gen_device}).\n")

    # ------------------------------------------------------------------
    # Generate keywords
    # ------------------------------------------------------------------
    n_written = 0
    lines_since_push = 0
    t_start = time.perf_counter()
    with open(output_path, "a", encoding="utf-8") as fout:
        with tqdm(total=len(pending), unit="queries", desc="Generating keywords") as pbar:
            for i in range(0, len(pending), args.batch_size):
                batch   = pending[i : i + args.batch_size]
                qids    = [b[0] for b in batch]
                queries = [b[1] for b in batch]

                prompts     = [build_prompt(q, args.lang, tokenizer, args.model) for q in queries]
                raw_outputs, truncated_flags = generate_batch(prompts, model, tokenizer, gen_device)

                for qid, query, raw, truncated in zip(qids, queries, raw_outputs, truncated_flags):
                    keywords = parse_keywords(raw, truncated)
                    record = {
                        "query_id": qid,
                        "query":    query,
                        "language": args.lang,
                        "keywords": keywords,
                    }
                    fout.write(json.dumps(record, ensure_ascii=False) + "\n")
                    n_written += 1
                    lines_since_push += 1

                fout.flush()
                if HF_REPO and args.hf_push_every and lines_since_push >= args.hf_push_every:
                    push_to_hf(output_path, HF_REPO)
                    lines_since_push = 0
                elapsed = time.perf_counter() - t_start
                pbar.set_postfix({"q/s": f"{n_written / elapsed:.2f}"})
                pbar.update(len(batch))

    if HF_REPO and args.hf_push_every and lines_since_push > 0:
        push_to_hf(output_path, HF_REPO)

    elapsed = time.perf_counter() - t_start
    mins, secs = divmod(int(elapsed), 60)
    hours, mins = divmod(mins, 60)
    print(f"\nDone. {n_written:,} records written to {output_path}")
    print(f"Time: {hours:02d}:{mins:02d}:{secs:02d} | Throughput: {n_written / elapsed:.2f} queries/sec")


if __name__ == "__main__":
    import os
    from codecarbon import EmissionsTracker

    _visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    _gpu_ids = [int(x) for x in _visible.split(",")] if _visible else [0]

    with EmissionsTracker(
        project_name="06_generate_keywords",
        output_dir="logs/",
        output_file="emissions.csv",
        log_level="warning",
        gpu_ids=_gpu_ids,
    ):
        main()
