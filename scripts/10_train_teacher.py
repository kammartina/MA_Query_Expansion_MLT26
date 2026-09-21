
"""
Fine-tune the teacher encoder on enriched training queries (Phase 1).

Trains Alibaba-NLP/gte-multilingual-base with MultipleNegativesRankingLoss
(InfoNCE) on (enriched_query, positive_passage, negative_passage) triples,
mixing EN + DE + SK into a single shuffled training set -- no
language-specific batches (PROJECT_PIPELINE.md §7.4). After training, the
teacher is frozen permanently: it is only ever used to (a) initialise the
Phase 2 student, (b) cache query/passage embeddings (§7.5), (c) encode
passages for the FAISS indexes (§9).

Objective: for each (enriched_query, positive_passage) pair, pull the pair
together and push it apart from every other passage in the batch (in-batch
negatives) plus the pre-mined hard negative already present in each row
(§7.2: "Hard negatives from mMARCO are mixed in as additional negatives").

Hyperparameters follow PROJECT_PIPELINE.md §7.3: lr=2e-5, batch size=64,
AdamW (weight_decay=0.01), 10% linear warmup then cosine decay, 3-5 epochs.

Uses the sentence-transformers 5.x Trainer API (SentenceTransformerTrainer),
the currently supported training path.

Dev monitoring caveat: keywords were only ever generated for TRAINING
queries (§5.1), so there is no enriched dev set. Dev loss here is computed
on plain (query, positive_passage) pairs from data/processed/dev_{lang}.jsonl
using the same in-batch-negative loss -- a sanity check against
overfitting/collapse, not a faithful measure of enriched-query retrieval
quality. Real MRR@10/nDCG@10 evaluation happens later (§11), once FAISS
indexes exist. Dev loss also drives early stopping within the 3-5 epoch
range the doc allows.

Input:
    data/enriched/train_enriched_{en,de,sk}.jsonl, or
    data/enriched/train_enriched_{en,de,sk}_{tag}.jsonl if --tag is set   (§6.2)
    data/processed/dev_{en,de,sk_madlad_7b}.jsonl    (loss monitoring only)

Output:
    models/teacher/ (or models/teacher_{tag}/ if --tag is set, unless --output-dir
                     overrides this explicitly) -- the fine-tuned SentenceTransformer
                     checkpoint (local)
    <HF_REPO>/models/teacher[_{tag}]/checkpoint-N/   -- pushed to HF after EACH epoch's
                                                  checkpoint save, so a mid-training
                                                  interruption (e.g. a maintenance
                                                  window) only loses progress since the last epoch
    <HF_REPO>/models/teacher[_{tag}]/         -- the final clean model, pushed once training finishes
    (skip all HF pushes with --no-push)

Usage:
    python scripts/10_train_teacher.py
    python scripts/10_train_teacher.py --epochs 3 --batch-size 32
    python scripts/10_train_teacher.py --no-push
    CUDA_VISIBLE_DEVICES=2 python scripts/10_train_teacher.py
    python scripts/10_train_teacher.py --tag promptv3   # reads train_enriched_*_promptv3.jsonl,
                                                          # saves to models/teacher_promptv3/,
                                                          # pushes to models/teacher_promptv3/ on HF

    All implemented arguments:
        --epochs      N     max epochs, default: 5 (ceiling; early stopping via --patience usually stops sooner)
        --batch-size  N     per-device batch size, default: 64
        --lr          F     learning rate, default: 2e-5
        --patience    N     early-stopping patience on dev loss, default: 2
        --tag         TAG   identifies which enriched-queries run to train on, e.g. 'promptv3';
                             default: none (reads the unsuffixed v1 files). Also sets the default
                             --output-dir and HF push path to models/teacher_{tag}/, so one flag
                             keeps input, local output, and HF path all in sync.
        --output-dir  PATH  where to save the teacher, default: models/teacher/ (or models/teacher_{tag}/
                             if --tag is set); overrides the --tag-derived default when given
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

ROOT         = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENRICHED_DIR = os.path.join(ROOT, "data", "enriched")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")
OUTPUT_DIR   = os.path.join(ROOT, "models", "teacher")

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

    def __init__(self, hf_repo: str, model_name: str):
        self.hf_repo = hf_repo
        self.model_name = model_name

    def on_save(self, args, state, control, **kwargs):
        output_dir: str = args.output_dir or ""
        ckpt_dir = os.path.join(output_dir, f"checkpoint-{state.global_step}")
        if not os.path.isdir(ckpt_dir):
            return
        repo_path = f"models/{self.model_name}/checkpoint-{state.global_step}"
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


def push_final_model_to_hf(local_dir: str, hf_repo: str, model_name: str) -> None:
    try:
        HfApi().upload_folder(
            folder_path=local_dir,
            path_in_repo=f"models/{model_name}",
            repo_id=hf_repo,
            repo_type="dataset",
            ignore_patterns=["checkpoint-*"],
        )
        print(f"  [HF] Pushed final models/{model_name} -> {hf_repo}")
    except Exception as e:
        print(f"  [HF] Final model push failed: {e}")


def load_train_dataset(tag: str | None) -> Dataset:
    suffix = f"_{tag}" if tag else ""
    records = []
    for lang in LANGUAGES:
        path = os.path.join(ENRICHED_DIR, f"train_enriched_{lang}{suffix}.jsonl")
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
    parser = argparse.ArgumentParser(description="Phase 1: fine-tune the teacher encoder on enriched queries.")
    parser.add_argument("--epochs", type=int, default=5, help="Max epochs (default: 5, ceiling of §7.3's 3-5 range).")
    parser.add_argument("--batch-size", type=int, default=64, help="Per-device batch size (default: 64, §7.3).")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate (default: 2e-5, §7.3).")
    parser.add_argument("--patience", type=int, default=2, help="Early-stopping patience on dev loss (default: 2).")
    parser.add_argument("--tag", default=None,
                         help="Identifies which enriched-queries run to train on, e.g. 'promptv3' "
                              "(reads train_enriched_*_promptv3.jsonl). Also sets the default "
                              "--output-dir and HF push path to models/teacher_{tag}/. Default: "
                              "none, reads the unsuffixed v1 files and writes to models/teacher/.")
    parser.add_argument("--output-dir", default=None,
                         help=f"Where to save the teacher (default: {OUTPUT_DIR}, or models/teacher_{{tag}}/ "
                              "if --tag is set). Overrides the --tag-derived default when given.")
    parser.add_argument("--no-push", action="store_true", help="Skip pushing checkpoints/final model to Hugging Face.")
    args = parser.parse_args()

    model_name = f"teacher_{args.tag}" if args.tag else "teacher"
    output_dir = args.output_dir or os.path.join(ROOT, "models", model_name)

    push_enabled = not args.no_push and bool(HF_REPO)
    if not args.no_push and not HF_REPO:
        print("Note: HF_REPO not set in .env -- checkpoint/final-model pushes to Hugging Face are disabled.")

    print("Loading base model:", BASE_MODEL)
    model = SentenceTransformer(BASE_MODEL, trust_remote_code=True)

    print("\nLoading data...")
    train_dataset = load_train_dataset(args.tag)
    dev_dataset = load_dev_dataset()

    train_loss = losses.MultipleNegativesRankingLoss(model)

    training_args = SentenceTransformerTrainingArguments(
        output_dir=output_dir,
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
        callbacks.append(HfCheckpointPushCallback(HF_REPO, model_name))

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

    print(f"\nSaving frozen teacher -> {output_dir}")
    model.save(output_dir)

    if push_enabled:
        push_final_model_to_hf(output_dir, HF_REPO, model_name)


if __name__ == "__main__":
    main()
