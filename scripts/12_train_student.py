
"""
Fine-tune the student query encoder via distillation from the frozen teacher (Phase 2).

Initialises the student from the frozen teacher checkpoint (models/teacher/),
then trains ONLY the query encoder to produce, from the raw query alone, an
embedding that approximates the teacher's enriched-query embedding. The
passage encoder is never instantiated in this script at all -- it stays
frozen for the whole of Phase 2, and its outputs are already cached
(cache/teacher_passage_embeddings.pt, from script 11), so there is nothing
to run it on. Only the student's query-encoder forward+backward pass happens
live, each step (PROJECT_PIPELINE.md §8.1).

Combined loss (§8.2):
    L_total = alpha * L_dist + (1 - alpha) * L_cont
    L_dist = MSE(student_raw_query_emb, cached_teacher_enriched_query_emb)
    L_cont = InfoNCE(student_raw_query_emb vs cached passage embeddings), using
             IN-BATCH negatives: every other anchor's cached positive/negative
             in the batch also counts as a negative, not just each row's own
             single explicit negative. This mirrors Phase 1's approach and is
             a much stronger signal for negligible extra cost.

Uses a plain PyTorch training loop, not SentenceTransformerTrainer: the
Trainer API (used in script 10) assumes every loss input is text the model
encodes itself; here, target/positive/negative embeddings are pre-computed
vectors looked up by (language, id), not text -- that breaks the Trainer's
text-in assumption.

No dev-set monitoring or early stopping. Real cross-variant comparison
(§8.3) needs actual MRR@10/nDCG@10 against a FAISS index (§9, §11), which
does not exist yet, and no proxy dev-loss is available either (dev
queries/passages were never cached -- script 11 covers training data only).
Each variant instead trains for its full fixed schedule and saves the final
epoch, which is arguably more appropriate anyway: a fair ablation needs
identical training budgets across variants, not variable ones.

Input:
    models/teacher/ (or models/teacher_{tag}/ if --tag is set)     (frozen teacher,
                                               script 10; also the student's initial weights)
    cache/teacher_query_embeddings.pt        {(language, query_id): tensor}
    cache/teacher_passage_embeddings.pt      {(language, passage_id): tensor}
    (or cache/teacher_{tag}_{query,passage}_embeddings.pt if --tag is set)
    data/processed/train_{en,de,sk_madlad_7b}.jsonl   (raw query + passage IDs
                                               only -- passage TEXT is never
                                               needed in Phase 2)

Output:
    models/student_{variant}/, or models/student_{tag}_{variant}/ if --tag is set
                                               the trained student for that variant
    <HF_REPO>/models/student_{variant}/checkpoint-epochN/   pushed after each
                                               epoch, then deleted locally (path also
                                               gets the {tag}_ prefix if --tag is set)
    <HF_REPO>/models/student_{variant}/       final model, pushed once done
    results/dev/student_training_losses.csv  one row per (variant, epoch), APPENDED
                                               across separate runs -- so all four
                                               variants land in one comparable file
                                               instead of scattered across log files.
                                               The logged "variant" value gets the
                                               {tag}_ prefix too (e.g. promptv3_v1_dist_only),
                                               so --tag runs are distinguishable from the
                                               v1 runs of the same alpha-schedule variant
                                               sharing this file.

Usage:
    python scripts/12_train_student.py --variant v2_cont_only
    python scripts/12_train_student.py --variant v4_warmup --epochs 6
    CUDA_VISIBLE_DEVICES=0 python scripts/12_train_student.py --variant v1_dist_only --no-push
    python scripts/12_train_student.py --variant v1_dist_only --tag promptv3   # loads
        models/teacher_promptv3/ and cache/teacher_promptv3_*.pt, saves to
        models/student_promptv3_v1_dist_only/, logs variant "promptv3_v1_dist_only"

    All implemented arguments:
        --variant     v1_dist_only|v2_cont_only|v3_combined_fixed|v4_warmup   required, §8.3
                      (always one of these 4 alpha-schedule names -- selects which
                      ablation config trains, regardless of --tag)
        --epochs      N     total epochs, default: 6
        --batch-size  N     batch size, default: 64
        --lr          F     learning rate, default: 2e-5
        --tag         TAG   identifies which teacher/cache run to distil from, e.g.
                             'promptv3'; default: none (reads the unsuffixed v1
                             teacher/cache). Also prefixes the output dir, HF push
                             path, and the "variant" value logged to
                             student_training_losses.csv, so one flag keeps everything
                             for this run in sync and distinguishable from v1's.
        --teacher-dir PATH  frozen teacher checkpoint to initialise from, default:
                             models/teacher/ (or models/teacher_{tag}/ if --tag is
                             set); overrides the --tag-derived default when given
        --no-push           skip pushing checkpoints/final model to Hugging Face
"""

import argparse
import csv
import json
import os
import random
import shutil
from datetime import datetime, timezone

import torch
import torch.nn.functional as F
from dotenv import load_dotenv
from huggingface_hub import HfApi
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

load_dotenv()
HF_REPO = os.environ.get("HF_REPO")

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
CACHE_DIR     = os.path.join(ROOT, "cache")
TEACHER_DIR   = os.path.join(ROOT, "models", "teacher")
MODELS_DIR    = os.path.join(ROOT, "models")
RESULTS_DIR   = os.path.join(ROOT, "results", "dev")
RESULTS_CSV   = os.path.join(RESULTS_DIR, "student_training_losses.csv")
RESULTS_FIELDS = ["timestamp", "variant", "epoch", "total_epochs", "alpha", "L_dist", "L_cont", "L_total"]

TRAIN_PROCESSED_FILES = {
    "en": "train_en.jsonl",
    "de": "train_de.jsonl",
    "sk": "train_sk_madlad_7b.jsonl",
}
LANGUAGES = list(TRAIN_PROCESSED_FILES)

VARIANTS = {
    "v1_dist_only":      {"schedule": "constant", "alpha": 1.0},
    "v2_cont_only":       {"schedule": "constant", "alpha": 0.0},
    "v3_combined_fixed":  {"schedule": "constant", "alpha": 0.2},
    "v4_warmup":          {"schedule": "warmup", "warmup_epochs": 3, "warmup_alpha": 1.0, "combined_alpha": 0.2},
}


def get_alpha(cfg: dict, epoch_idx: int) -> float:
    """epoch_idx is 0-based."""
    if cfg["schedule"] == "constant":
        return cfg["alpha"]
    return cfg["warmup_alpha"] if epoch_idx < cfg["warmup_epochs"] else cfg["combined_alpha"]


def load_train_records() -> list:
    records = []
    for lang in LANGUAGES:
        path = os.path.join(PROCESSED_DIR, TRAIN_PROCESSED_FILES[lang])
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                records.append({
                    "language": lang,
                    "query_id": row["query_id"],
                    "query":    row["query"],
                    "pos_id":   row["positive_passage"]["id"],
                    "neg_id":   row["negative_passages"][0]["id"],
                })
    return records


def batches(records: list, batch_size: int, seed: int):
    rng = random.Random(seed)
    shuffled = records[:]
    rng.shuffle(shuffled)
    for i in range(0, len(shuffled), batch_size):
        yield shuffled[i:i + batch_size]


def encode_with_grad(model: SentenceTransformer, texts: list, device: str) -> torch.Tensor:
    """Forward pass WITH gradients -- model.encode() runs under no_grad and
    cannot be used for training. This mirrors how built-in sentence-transformers
    losses (e.g. MultipleNegativesRankingLoss) call the model internally."""
    features = model.preprocess(texts)
    # gte-multilingual-base's custom preprocess() adds non-tensor metadata
    # (e.g. "modality": "text") alongside input_ids/attention_mask -- only
    # tensors can be moved to device, everything else passes through as-is.
    features = {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in features.items()}
    output = model(features)
    return output["sentence_embedding"]


def contrastive_loss(student_embs: torch.Tensor, pos_embs: torch.Tensor,
                      neg_embs: torch.Tensor, temperature: float = 0.05) -> torch.Tensor:
    """InfoNCE with in-batch negatives: every row's positive/negative also
    serves as a negative for every OTHER row's anchor in the batch."""
    student_n = F.normalize(student_embs, dim=-1)
    candidates = torch.cat([pos_embs, neg_embs], dim=0)          # (2B, D)
    candidates_n = F.normalize(candidates, dim=-1)
    sims = student_n @ candidates_n.T / temperature              # (B, 2B)
    labels = torch.arange(student_embs.size(0), device=student_embs.device)  # row i's positive is candidates[i]
    return F.cross_entropy(sims, labels)


def log_epoch_result(variant: str, epoch: int, total_epochs: int, alpha: float,
                      l_dist: float, l_cont: float, l_total: float) -> None:
    """Append one row to results/dev/student_training_losses.csv, shared across
    all four variant runs, so they end up comparable in one place."""
    os.makedirs(RESULTS_DIR, exist_ok=True)
    write_header = not os.path.exists(RESULTS_CSV)
    with open(RESULTS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RESULTS_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerow({
            "timestamp":     datetime.now(timezone.utc).isoformat(),
            "variant":       variant,
            "epoch":         epoch,
            "total_epochs":  total_epochs,
            "alpha":         alpha,
            "L_dist":        l_dist,
            "L_cont":        l_cont,
            "L_total":       l_total,
        })


def push_dir_to_hf(local_dir: str, path_in_repo: str, hf_repo: str, ignore_patterns=None) -> bool:
    try:
        HfApi().upload_folder(
            folder_path=local_dir,
            path_in_repo=path_in_repo,
            repo_id=hf_repo,
            repo_type="dataset",
            ignore_patterns=ignore_patterns,
        )
        print(f"  [HF] Pushed {path_in_repo} -> {hf_repo}")
        return True
    except Exception as e:
        print(f"  [HF] Push failed for {path_in_repo}: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="Phase 2: distil the student query encoder from the frozen teacher.")
    parser.add_argument("--variant", required=True, choices=list(VARIANTS), help="Which of the 4 ablation variants to train (§8.3).")
    parser.add_argument("--epochs", type=int, default=6, help="Total epochs (default: 6, matching §8.4's train_student() default).")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64, matching §7.3's convention).")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5, matching §7.3's convention).")
    parser.add_argument("--tag", default=None,
                         help="Identifies which teacher/cache run to distil from, e.g. 'promptv3' "
                              "(defaults --teacher-dir to models/teacher_promptv3/ and reads "
                              "cache/teacher_promptv3_*.pt). Also prefixes the output dir, HF push "
                              "path, and the 'variant' value logged to student_training_losses.csv. "
                              "Default: none, uses the unsuffixed v1 teacher/cache.")
    parser.add_argument("--teacher-dir", default=None,
                         help=f"Frozen teacher checkpoint to initialise from (default: {TEACHER_DIR}, "
                              "or models/teacher_{tag}/ if --tag is set). Overrides the --tag-derived "
                              "default when given.")
    parser.add_argument("--no-push", action="store_true", help="Skip pushing checkpoints/final model to Hugging Face.")
    args = parser.parse_args()

    cfg = VARIANTS[args.variant]
    teacher_dir = args.teacher_dir or (os.path.join(ROOT, "models", f"teacher_{args.tag}") if args.tag else TEACHER_DIR)
    cache_prefix = f"teacher_{args.tag}" if args.tag else "teacher"
    model_name = f"student_{args.tag}_{args.variant}" if args.tag else f"student_{args.variant}"
    log_variant = f"{args.tag}_{args.variant}" if args.tag else args.variant
    output_dir = os.path.join(MODELS_DIR, model_name)
    os.makedirs(output_dir, exist_ok=True)

    push_enabled = not args.no_push and bool(HF_REPO)
    if not args.no_push and not HF_REPO:
        print("Note: HF_REPO not set in .env -- checkpoint/final-model pushes to Hugging Face are disabled.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading student from frozen teacher: {teacher_dir} (device={device})")
    student = SentenceTransformer(teacher_dir, trust_remote_code=True, device=device)

    print("Loading cached teacher embeddings...")
    teacher_query_cache = torch.load(os.path.join(CACHE_DIR, f"{cache_prefix}_query_embeddings.pt"))
    teacher_passage_cache = torch.load(os.path.join(CACHE_DIR, f"{cache_prefix}_passage_embeddings.pt"))

    print("Loading training records (raw queries, data/processed)...")
    records = load_train_records()
    print(f"  {len(records):,} rows (EN + DE + SK mixed)")

    optimizer = torch.optim.AdamW(student.parameters(), lr=args.lr, weight_decay=0.01)

    total_batches = (len(records) + args.batch_size - 1) // args.batch_size

    for epoch in range(args.epochs):
        alpha = get_alpha(cfg, epoch)
        student.train()
        running_dist = running_cont = running_total = 0.0
        n_steps = 0

        pbar = tqdm(batches(records, args.batch_size, seed=1000 + epoch),
                    total=total_batches, desc=f"Epoch {epoch + 1}/{args.epochs}")
        for batch in pbar:
            queries = [r["query"] for r in batch]
            target_embs = torch.stack([teacher_query_cache[(r["language"], r["query_id"])] for r in batch]).to(device)
            pos_embs = torch.stack([teacher_passage_cache[(r["language"], r["pos_id"])] for r in batch]).to(device)
            neg_embs = torch.stack([teacher_passage_cache[(r["language"], r["neg_id"])] for r in batch]).to(device)

            student_embs = encode_with_grad(student, queries, device)

            l_dist = F.mse_loss(student_embs, target_embs)
            l_cont = contrastive_loss(student_embs, pos_embs, neg_embs)
            loss = alpha * l_dist + (1 - alpha) * l_cont

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_dist += l_dist.item()
            running_cont += l_cont.item()
            running_total += loss.item()
            n_steps += 1
            pbar.set_postfix(L_dist=f"{l_dist.item():.4f}", L_cont=f"{l_cont.item():.4f}", L_total=f"{loss.item():.4f}")

        avg_dist = running_dist / n_steps
        avg_cont = running_cont / n_steps
        avg_total = running_total / n_steps

        print(f"Epoch {epoch + 1}/{args.epochs} | alpha={alpha:.2f} | "
              f"L_dist={avg_dist:.4f} | L_cont={avg_cont:.4f} | "
              f"L_total={avg_total:.4f}")

        log_epoch_result(log_variant, epoch + 1, args.epochs, alpha, avg_dist, avg_cont, avg_total)

        if push_enabled:
            ckpt_dir = os.path.join(output_dir, f"_epoch{epoch + 1}_tmp")
            student.save(ckpt_dir)
            pushed = push_dir_to_hf(ckpt_dir, f"models/{model_name}/checkpoint-epoch{epoch + 1}", HF_REPO)
            if pushed:
                shutil.rmtree(ckpt_dir)

    print(f"\nSaving final student ({log_variant}) -> {output_dir}")
    student.save(output_dir)

    if push_enabled:
        push_dir_to_hf(output_dir, f"models/{model_name}", HF_REPO, ignore_patterns=["_epoch*_tmp"])


if __name__ == "__main__":
    main()
