
"""
Fine-tune the pseudo-doc pipeline's student query encoder via distillation
from its frozen teacher (PROJECT_PIPELINE.md §15.6, analog of script 12).

Identical procedure to script 12 in every respect except which teacher it
distills from: initialises from models/teacher_pseudodoc/ (script 21) and
distills against cache/teacher_pseudodoc_{query,passage}_embeddings.pt
(script 22). Same 4 alpha-schedule variants (§8.3), same combined loss
(alpha * L_dist + (1-alpha) * L_cont), same in-batch-negative contrastive
loss, same plain PyTorch training loop (not SentenceTransformerTrainer, for
the same reason as script 12: targets here are pre-computed vectors, not text).

Training data is loaded from data/processed/train_{lang}.jsonl -- the SAME
raw-query files script 12 uses, NOT data/enriched_pseudodoc/. This isn't an
oversight: Phase 2 always trains the student on the RAW query regardless of
expansion type (§1, "The core asymmetry") -- only Phase 1 teacher training
ever sees the enriched_query. The student never sees a pseudo-document (or
a keyword list) directly; it only ever learns to approximate its own
teacher's enriched-query embedding from the raw query alone.

Deviations from script 12: none in the training logic. Only paths, output
directory names (student_pseudodoc_{variant}), and the training-loss log
file differ -- kept as a SEPARATE CSV
(results/dev/student_pseudodoc_training_losses.csv) rather than appending
to the keyword pipeline's results/dev/student_training_losses.csv, since
mixing two different teachers' loss curves (different embedding spaces,
not comparable magnitudes) into one file would be misleading.

Input:
    models/teacher_pseudodoc/                          (frozen teacher, script 21;
                                                          also the student's initial weights)
    cache/teacher_pseudodoc_query_embeddings.pt        {(language, query_id): tensor}
    cache/teacher_pseudodoc_passage_embeddings.pt      {(language, passage_id): tensor}
    data/processed/train_{en,de,sk_madlad_7b}.jsonl    (raw query + passage IDs only)

Output:
    models/student_pseudodoc_{variant}/                the trained student for that variant
    <HF_REPO>/models/student_pseudodoc_{variant}/checkpoint-epochN/   pushed after each
                                               epoch, then deleted locally
    <HF_REPO>/models/student_pseudodoc_{variant}/       final model, pushed once done
    results/dev/student_pseudodoc_training_losses.csv  one row per (variant, epoch), APPENDED
                                               across separate runs

Usage:
    python scripts/23_train_student_pseudodoc.py --variant v2_cont_only
    python scripts/23_train_student_pseudodoc.py --variant v4_warmup --epochs 6
    CUDA_VISIBLE_DEVICES=0 python scripts/23_train_student_pseudodoc.py --variant v1_dist_only --no-push

    All implemented arguments:
        --variant     v1_dist_only|v2_cont_only|v3_combined_fixed|v4_warmup   required, §8.3
        --epochs      N     total epochs, default: 6
        --batch-size  N     batch size, default: 64
        --lr          F     learning rate, default: 2e-5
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
TEACHER_DIR   = os.path.join(ROOT, "models", "teacher_pseudodoc")
MODELS_DIR    = os.path.join(ROOT, "models")
RESULTS_DIR   = os.path.join(ROOT, "results", "dev")
RESULTS_CSV   = os.path.join(RESULTS_DIR, "student_pseudodoc_training_losses.csv")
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
    """Append one row to results/dev/student_pseudodoc_training_losses.csv,
    shared across all four variant runs, so they end up comparable in one place."""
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
    parser = argparse.ArgumentParser(description="Phase 2 (pseudo-doc pipeline): distil the student query encoder from the frozen teacher.")
    parser.add_argument("--variant", required=True, choices=list(VARIANTS), help="Which of the 4 ablation variants to train (§8.3).")
    parser.add_argument("--epochs", type=int, default=6, help="Total epochs (default: 6, matching script 12's default).")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size (default: 64, matching §7.3's convention).")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5, matching §7.3's convention).")
    parser.add_argument("--no-push", action="store_true", help="Skip pushing checkpoints/final model to Hugging Face.")
    args = parser.parse_args()

    cfg = VARIANTS[args.variant]
    output_dir = os.path.join(MODELS_DIR, f"student_pseudodoc_{args.variant}")
    os.makedirs(output_dir, exist_ok=True)

    push_enabled = not args.no_push and bool(HF_REPO)
    if not args.no_push and not HF_REPO:
        print("Note: HF_REPO not set in .env -- checkpoint/final-model pushes to Hugging Face are disabled.")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading student from frozen teacher: {TEACHER_DIR} (device={device})")
    student = SentenceTransformer(TEACHER_DIR, trust_remote_code=True, device=device)

    print("Loading cached teacher embeddings...")
    teacher_query_cache = torch.load(os.path.join(CACHE_DIR, "teacher_pseudodoc_query_embeddings.pt"))
    teacher_passage_cache = torch.load(os.path.join(CACHE_DIR, "teacher_pseudodoc_passage_embeddings.pt"))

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

        log_epoch_result(args.variant, epoch + 1, args.epochs, alpha, avg_dist, avg_cont, avg_total)

        if push_enabled:
            ckpt_dir = os.path.join(output_dir, f"_epoch{epoch + 1}_tmp")
            student.save(ckpt_dir)
            pushed = push_dir_to_hf(ckpt_dir, f"models/student_pseudodoc_{args.variant}/checkpoint-epoch{epoch + 1}", HF_REPO)
            if pushed:
                shutil.rmtree(ckpt_dir)

    print(f"\nSaving final student ({args.variant}) -> {output_dir}")
    student.save(output_dir)

    if push_enabled:
        push_dir_to_hf(output_dir, f"models/student_pseudodoc_{args.variant}", HF_REPO, ignore_patterns=["_epoch*_tmp"])


if __name__ == "__main__":
    main()
