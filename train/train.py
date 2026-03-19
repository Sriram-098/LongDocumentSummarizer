"""
train.py
========
Fine-tune BART for abstractive patent summarization using Hugging Face
Seq2SeqTrainer.

Quick smoke-test (no GPU required, ~2 minutes):
    python train.py --smoke_test

Full training (point at your BigPatent JSONL file):
    python train.py --data path/to/bigpatent.jsonl

Override any config.yaml value from the CLI, e.g.:
    python train.py --data data.jsonl --epochs 5 --lr 2e-5 --fp16
"""

from __future__ import annotations

import argparse
import os
import sys

import yaml
import numpy as np

# -- Add parent dir so Datasets/ helpers are importable if needed
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Datasets"))

from data_loader import load_jsonl, load_synthetic, split_dataset
from dataset import PatentSumDataset

import torch
import evaluate as hf_evaluate
from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    EarlyStoppingCallback,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str) -> dict:
    with open(config_path, "r") as fh:
        cfg = yaml.safe_load(fh)
    return cfg


def build_compute_metrics(tokenizer, rouge_metric):
    """Return a compute_metrics function compatible with Seq2SeqTrainer."""

    def compute_metrics(eval_pred):
        predictions, labels = eval_pred

        # predictions may be tuple (logits, ...) from generate()
        if isinstance(predictions, tuple):
            predictions = predictions[0]

        decoded_preds = tokenizer.batch_decode(predictions, skip_special_tokens=True)

        # Replace -100 in labels (padding) before decoding
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Newline-separate sentences for ROUGE (standard practice)
        decoded_preds = ["\n".join(p.strip().split(". ")) for p in decoded_preds]
        decoded_labels = ["\n".join(l.strip().split(". ")) for l in decoded_labels]

        result = rouge_metric.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True,
        )

        # Scale to 0–100 for readability
        result = {k: round(v * 100, 4) for k, v in result.items()}

        # Prediction length (in tokens)
        prediction_lens = [
            np.count_nonzero(p != tokenizer.pad_token_id) for p in predictions
        ]
        result["gen_len"] = round(np.mean(prediction_lens), 4)
        return result

    return compute_metrics


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    # ---- CLI ---------------------------------------------------------------
    parser = argparse.ArgumentParser(
        description="Fine-tune BART on BigPatent for hierarchical summarization"
    )
    parser.add_argument(
        "--config",
        default=os.path.join(os.path.dirname(__file__), "config.yaml"),
        help="Path to config.yaml",
    )
    parser.add_argument("--data",       default=None,  help="BigPatent JSONL path")
    parser.add_argument("--output_dir", default=None,  help="Override output_dir")
    parser.add_argument("--model_name", default=None,  help="Override model_name")
    parser.add_argument("--epochs",     type=float, default=None)
    parser.add_argument("--lr",         type=float, default=None)
    parser.add_argument("--batch_size", type=int,   default=None)
    parser.add_argument("--max_docs",   type=int,   default=None)
    parser.add_argument("--fp16",       action="store_true", default=None)
    parser.add_argument(
        "--smoke_test",
        action="store_true",
        help="Run a tiny smoke test (synthetic data, 1 epoch, fast exit)",
    )
    args = parser.parse_args()

    # ---- Config ------------------------------------------------------------
    cfg = load_config(args.config)

    # CLI overrides
    if args.data:        cfg["data_path"]             = args.data
    if args.output_dir:  cfg["output_dir"]             = args.output_dir
    if args.model_name:  cfg["model_name"]             = args.model_name
    if args.epochs:      cfg["num_train_epochs"]       = args.epochs
    if args.lr:          cfg["learning_rate"]          = args.lr
    if args.batch_size:  cfg["per_device_train_batch_size"] = args.batch_size
    if args.fp16:        cfg["fp16"]                   = True

    if args.smoke_test:
        print("\n[train] *** SMOKE TEST MODE — synthetic data, 1 epoch ***\n")
        cfg["data_path"]             = None
        cfg["num_train_epochs"]      = 1
        cfg["max_input_len"]         = 128
        cfg["max_target_len"]        = 64
        cfg["per_device_train_batch_size"] = 1
        cfg["per_device_eval_batch_size"]  = 1
        cfg["gradient_accumulation_steps"] = 1
        cfg["warmup_steps"]          = 0
        cfg["save_steps"]            = 999999
        cfg["eval_steps"]            = 999999
        cfg["logging_steps"]         = 1
        cfg["fp16"]                  = False
        cfg["output_dir"]            = os.path.join(cfg["output_dir"], "smoke")
        max_docs = 10
    else:
        max_docs = args.max_docs or 50_000

    os.makedirs(cfg["output_dir"], exist_ok=True)

    # ---- Data --------------------------------------------------------------
    data_path = cfg.get("data_path")
    if data_path and os.path.exists(data_path):
        records = load_jsonl(data_path, max_docs=max_docs)
    else:
        if not args.smoke_test:
            print("[train] WARNING: no data file found — falling back to synthetic data.")
        records = load_synthetic()

    train_records, val_records, _ = split_dataset(
        records,
        train_ratio=cfg.get("train_ratio", 0.90),
        val_ratio=cfg.get("val_ratio", 0.05),
    )

    # ---- Tokenizer & Model -------------------------------------------------
    model_name = cfg["model_name"]
    print(f"[train] Loading tokenizer & model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name)

    # ---- Datasets ----------------------------------------------------------
    max_input  = cfg.get("max_input_len",  1024)
    max_target = cfg.get("max_target_len", 256)

    train_dataset = PatentSumDataset(train_records, tokenizer, max_input, max_target)
    val_dataset   = PatentSumDataset(val_records,   tokenizer, max_input, max_target)
    print(f"[train] Train size={len(train_dataset)}, Val size={len(val_dataset)}")

    # ---- Collator ----------------------------------------------------------
    data_collator = DataCollatorForSeq2Seq(
        tokenizer,
        model=model,
        label_pad_token_id=-100,
        pad_to_multiple_of=8 if cfg.get("fp16") else None,
    )

    # ---- ROUGE -------------------------------------------------------------
    rouge = hf_evaluate.load("rouge")
    compute_metrics = build_compute_metrics(tokenizer, rouge)

    # ---- Training Arguments -----------------------------------------------
    training_args = Seq2SeqTrainingArguments(
        output_dir=cfg["output_dir"],
        num_train_epochs=cfg.get("num_train_epochs", 3),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 2),
        per_device_eval_batch_size=cfg.get("per_device_eval_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        learning_rate=cfg.get("learning_rate", 3e-5),
        weight_decay=cfg.get("weight_decay", 0.01),
        warmup_steps=cfg.get("warmup_steps", 200),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        fp16=cfg.get("fp16", False),
        predict_with_generate=True,
        generation_num_beams=cfg.get("num_beams", 4),
        generation_max_length=max_target,
        evaluation_strategy="steps",
        save_strategy="steps",
        save_steps=cfg.get("save_steps", 500),
        eval_steps=cfg.get("eval_steps", 500),
        logging_steps=cfg.get("logging_steps", 50),
        save_total_limit=cfg.get("save_total_limit", 3),
        load_best_model_at_end=cfg.get("load_best_model_at_end", True),
        metric_for_best_model=cfg.get("metric_for_best_model", "rouge2"),
        greater_is_better=True,
        report_to="none",
    )

    # ---- Trainer -----------------------------------------------------------
    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3)],
    )

    # ---- Train! ------------------------------------------------------------
    print("\n[train] Starting training ...\n")
    trainer.train()

    # ---- Save best model ---------------------------------------------------
    best_dir = os.path.join(cfg["output_dir"], "best")
    trainer.save_model(best_dir)
    tokenizer.save_pretrained(best_dir)
    print(f"\n[train] Best model saved to: {best_dir}")

    # ---- Final eval --------------------------------------------------------
    print("\n[train] Running final evaluation on validation set ...")
    metrics = trainer.evaluate()
    print("[train] Eval metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
