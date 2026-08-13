
"""
Fine-tune the pseudo-doc pipeline's teacher encoder on enriched training
queries (PROJECT_PIPELINE.md §15.4, analog of script 10).

Identical training procedure to script 10/§7: same base model
(Alibaba-NLP/gte-multilingual-base), same MultipleNegativesRankingLoss
(InfoNCE) objective, same EN+DE+SK mixed-batch strategy (§7.4), same
hyperparameters (§7.3: lr=2e-5, batch size=64, AdamW, 10% warmup + cosine
decay, 3-5 epochs). The only difference is the input data: enriched_query
here is "raw query </s> pseudo-document" (script 20) instead of "raw query
</s> keywords" (script 09).

This produces a SEPARATE teacher from script 10's -- see §15.1: since the
teacher is a single shared encoder for both queries and passages, training
it on pseudo-doc-enriched queries changes the same weights that encode
passages, so this pipeline needs its own frozen teacher, its own cached
embeddings (script 22), its own FAISS index (script 24) -- none of the
keyword pipeline's artifacts are reused past this point.

Dev monitoring caveat (same as script 10): pseudo-documents were only ever
generated for TRAINING queries (script 17), so there is no enriched dev
set. Dev loss here is computed on plain (query, positive_passage) pairs --
a sanity check against overfitting/collapse, not a faithful measure of
enriched-query retrieval quality. Real MRR@10/nDCG@10 evaluation happens
later (§15.7/script 16), once this teacher's FAISS index exists.

Input:
    data/enriched_pseudodoc/train_enriched_{en,de,sk}.jsonl   (script 20)
    data/processed/dev_{en,de,sk_madlad_7b}.jsonl              (loss monitoring only)

Output:
    models/teacher_pseudodoc/                          -- the fine-tuned SentenceTransformer checkpoint (local)
    <HF_REPO>/models/teacher_pseudodoc/checkpoint-N/    -- pushed to HF after EACH epoch's checkpoint save
    <HF_REPO>/models/teacher_pseudodoc/                 -- the final clean model, pushed once training finishes
    (skip all HF pushes with --no-push)

Usage:
    python scripts/21_train_teacher_pseudodoc.py
    python scripts/21_train_teacher_pseudodoc.py --epochs 3 --batch-size 32
    python scripts/21_train_teacher_pseudodoc.py --no-push
    CUDA_VISIBLE_DEVICES=2 python scripts/21_train_teacher_pseudodoc.py

    All implemented arguments:
        --epochs      N     max epochs, default: 5 (ceiling; early stopping via --patience usually stops sooner)
        --batch-size  N     per-device batch size, default: 64
        --lr          F     learning rate, default: 2e-5
        --patience    N     early-stopping patience on dev loss, default: 2
        --output-dir  PATH  where to save the teacher, default: models/teacher_pseudodoc/
        --no-push           skip pushing checkpoints/final model to Hugging Face
"""

import argparse
import json
import os

from datasets import Dataset
from dotenv import load_dotenv
from huggingface_hub import HfApi
from sentence_transformers import (
    SentenceTransformer,
    SentenceTransformerTrainer,
    SentenceTransformerTrainingArguments,
)
from sentence_transformers.sentence_transformer import losses
from transformers import EarlyStoppingCallback, TrainerCallback

load_dotenv()
HF_REPO = os.environ.get("HF_REPO")

ROOT          = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENRICHED_DIR  = os.path.join(ROOT, "data", "enriched_pseudodoc")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUTPUT_DIR    = os.path.join(ROOT, "models", "teacher_pseudodoc")

BASE_MODEL = "Alibaba-NLP/gte-multilingual-base"

TRAIN_FILES = {
    "en": "train_enriched_en.jsonl",
    "de": "train_enriched_de.jsonl",
    "sk": "train_enriched_sk.jsonl",
}
DEV_FILES = {
    "en": "dev_en.jsonl",
    "de": "dev_de.jsonl",
    "sk": "dev_sk_madlad_7b.jsonl",
}
LANGUAGES = list(TRAIN_FILES)


class HfCheckpointPushCallback(TrainerCallback):
    """Pushes each freshly-saved epoch checkpoint to the HF dataset repo.

    Guards against losing an in-progress run (e.g. a maintenance-window
    reboot mid-training): only the epochs after the last successful push
    would need to be redone, not the whole run.
    """

    def __init__(self, hf_repo: str):
        self.hf_repo = hf_repo

    def on_save(self, args, state, control, **kwargs):
        output_dir: str = args.output_dir or ""
        ckpt_dir = os.path.join(output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            return
        repo_path = f"models/teacher_pseudodoc/checkpoint-{state.global_step}"
        try:
            HfApi().upload_folder(
                folder_path=ckpt_dir,
                path_in_repo=repo_path,
                repo_id=self.hf_repo,
                repo_type="dataset",
            )
            print(f"  [HF] Pushed {repo_path} -> {self.hf_repo}")
        except Exception as e:
            print(f"  [HF] Checkpoint push failed (will retry at next epoch save): {e}")


def push_final_model_to_hf(local_dir: str, hf_repo: str) -> None:
    try:
        HfApi().upload_folder(
            folder_path=local_dir,
            path_in_repo="models/teacher_pseudodoc",
            repo_id=hf_repo,
            repo_type="dataset",
            ignore_patterns=["checkpoint-*"],
        )
        print(f"  [HF] Pushed final models/teacher_pseudodoc -> {hf_repo}")
    except Exception as e:
        print(f"  [HF] Final model push failed: {e}")


def load_train_dataset() -> Dataset:
    records = []
    for lang in LANGUAGES:
        path = os.path.join(ENRICHED_DIR, TRAIN_FILES[lang])
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                records.append({
                    "anchor":   row["enriched_query"],
                    "positive": row["positive_passage"]["text"],
                    "negative": row["negative_passages"][0]["text"],
                })
        print(f"  [{lang.upper()}] {len(records):,} cumulative rows loaded")
    dataset = Dataset.from_list(records).shuffle(seed=42)
    print(f"  Train set: {len(dataset):,} rows (EN + DE + SK mixed)")
    return dataset


def load_dev_dataset() -> Dataset:
    records = []
    for lang in LANGUAGES:
        path = os.path.join(PROCESSED_DIR, DEV_FILES[lang])
        with open(path, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                records.append({
                    "anchor":   row["query"],
                    "positive": row["positive_passage"]["text"],
                })
    dataset = Dataset.from_list(records).shuffle(seed=42)
    print(f"  Dev set: {len(dataset):,} rows (EN + DE + SK mixed, plain query -- see caveat in docstring)")
    return dataset


def main():
    parser = argparse.ArgumentParser(description="Phase 1 (pseudo-doc pipeline): fine-tune the teacher encoder on enriched queries.")
    parser.add_argument("--epochs", type=int, default=5, help="Max epochs (default: 5, ceiling of §7.3's 3-5 range).")
    parser.add_argument("--batch-size", type=int, default=64, help="Per-device batch size (default: 64, §7.3).")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5, §7.3).")
    parser.add_argument("--patience", type=int, default=2, help="Early-stopping patience on dev loss (default: 2).")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help=f"Where to save the teacher (default: {OUTPUT_DIR}).")
    parser.add_argument("--no-push", action="store_true", help="Skip pushing checkpoints/final model to Hugging Face.")
    args = parser.parse_args()

    push_enabled = not args.no_push and bool(HF_REPO)
    if not args.no_push and not HF_REPO:
        print("Note: HF_REPO not set in .env -- checkpoint/final-model pushes to Hugging Face are disabled.")

    print("Loading base model:", BASE_MODEL)
    model = SentenceTransformer(BASE_MODEL, trust_remote_code=True)

    print("\nLoading data...")
    train_dataset = load_train_dataset()
    dev_dataset = load_dev_dataset()

    train_loss = losses.MultipleNegativesRankingLoss(model)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        warmup_ratio=0.1,
        lr_scheduler_type="cosine",
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        logging_steps=50,
        bf16=True,
        report_to="none",
    )

    callbacks = [EarlyStoppingCallback(early_stopping_patience=args.patience)]
    if push_enabled:
        callbacks.append(HfCheckpointPushCallback(HF_REPO))

    trainer = SentenceTransformerTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=dev_dataset,
        loss=train_loss,
        callbacks=callbacks,
    )

    print("\nTraining...")
    trainer.train()

    print(f"\nSaving frozen teacher -> {args.output_dir}")
    model.save(args.output_dir)

    if push_enabled:
        push_final_model_to_hf(args.output_dir, HF_REPO)


if __name__ == "__main__":
    main()
