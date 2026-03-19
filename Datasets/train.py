"""
Fine-tune BART on BigPatent for abstractive patent summarization.

Usage:
    python Datasets/train.py \
        --output_dir ./checkpoints \
        --num_train_epochs 3 \
        --per_device_train_batch_size 2 \
        --max_train_samples 5000
"""

import argparse
import os
import json
import numpy as np
from datasets import Dataset, DatasetDict
from transformers import (
    BartForConditionalGeneration,
    BartTokenizer,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
)
import evaluate

MODEL_NAME = "facebook/bart-base"   # use bart-large-cnn for better quality
MAX_INPUT_LEN = 1024
MAX_TARGET_LEN = 256


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def load_jsonl(path: str, max_samples: int = None):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_samples and i >= max_samples:
                break
            obj = json.loads(line.strip())
            desc = obj.get("description", "").strip()
            abst = obj.get("abstract", "").strip()
            if desc and abst:
                records.append({"document": desc, "summary": abst})
    return records


def load_tfds_bigpatent(split: str, max_samples: int = 5000, cpc: str = "a"):
    """Load directly from tensorflow-datasets if no local file is given."""
    import tensorflow_datasets as tfds
    ds = tfds.load(f"big_patent/{cpc}", split=f"{split}[:{max_samples}]", as_supervised=True)
    records = []
    for desc, abst in ds:
        records.append({
            "document": desc.numpy().decode("utf-8"),
            "summary": abst.numpy().decode("utf-8"),
        })
    return records


def build_hf_dataset(train_records, val_records):
    return DatasetDict({
        "train": Dataset.from_list(train_records),
        "validation": Dataset.from_list(val_records),
    })


# ---------------------------------------------------------------------------
# Tokenization
# ---------------------------------------------------------------------------

def preprocess(examples, tokenizer):
    inputs = tokenizer(
        examples["document"],
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding=False,
    )
    targets = tokenizer(
        examples["summary"],
        max_length=MAX_TARGET_LEN,
        truncation=True,
        padding=False,
    )
    inputs["labels"] = targets["input_ids"]
    return inputs


# ---------------------------------------------------------------------------
# ROUGE metric
# ---------------------------------------------------------------------------

def make_compute_metrics(tokenizer):
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        result = rouge.compute(predictions=decoded_preds, references=decoded_labels, use_stemmer=True)
        return {k: round(v, 4) for k, v in result.items()}

    return compute_metrics


# ---------------------------------------------------------------------------
# Training entry point
# ---------------------------------------------------------------------------

def train(args):
    print(f"Loading model: {MODEL_NAME}")
    tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)
    model = BartForConditionalGeneration.from_pretrained(MODEL_NAME)

    # Load data
    if args.train_file and os.path.exists(args.train_file):
        print(f"Loading training data from {args.train_file}")
        train_records = load_jsonl(args.train_file, args.max_train_samples)
        val_records = load_jsonl(args.val_file, args.max_val_samples) if args.val_file else train_records[:200]
    else:
        print("No local file — loading from tensorflow-datasets (BigPatent/a)...")
        train_records = load_tfds_bigpatent("train", args.max_train_samples)
        val_records = load_tfds_bigpatent("validation", args.max_val_samples)

    print(f"Train: {len(train_records)} | Val: {len(val_records)}")

    raw_ds = build_hf_dataset(train_records, val_records)
    tokenized_ds = raw_ds.map(
        lambda ex: preprocess(ex, tokenizer),
        batched=True,
        remove_columns=["document", "summary"],
    )

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8)

    training_args = Seq2SeqTrainingArguments(
        output_dir=args.output_dir,
        num_train_epochs=args.num_train_epochs,
        per_device_train_batch_size=args.per_device_train_batch_size,
        per_device_eval_batch_size=args.per_device_train_batch_size,
        warmup_steps=200,
        weight_decay=0.01,
        logging_dir=os.path.join(args.output_dir, "logs"),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LEN,
        fp16=args.fp16,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=make_compute_metrics(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print("Starting training...")
    trainer.train()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    print(f"Model saved to {args.output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="./checkpoints")
    parser.add_argument("--train_file", default=None)
    parser.add_argument("--val_file", default=None)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--per_device_train_batch_size", type=int, default=2)
    parser.add_argument("--max_train_samples", type=int, default=5000)
    parser.add_argument("--max_val_samples", type=int, default=500)
    parser.add_argument("--fp16", action="store_true")
    args = parser.parse_args()
    train(args)
