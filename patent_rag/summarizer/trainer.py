"""
Fine-tune BART on BigPatent for abstractive patent summarization.

Usage:
    python main.py train --cpc a --max_train_samples 5000 --epochs 3
"""

import os
import numpy as np
from typing import List, Tuple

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

MAX_INPUT_LEN = 1024
MAX_TARGET_LEN = 256


def _build_hf_dataset(train_records, val_records) -> DatasetDict:
    def to_dict(records):
        return [{"document": d, "summary": s} for _, d, s in records if d and s]

    return DatasetDict({
        "train": Dataset.from_list(to_dict(train_records)),
        "validation": Dataset.from_list(to_dict(val_records)),
    })


def _preprocess(examples, tokenizer):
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


def _make_compute_metrics(tokenizer):
    rouge = evaluate.load("rouge")

    def compute_metrics(eval_pred):
        preds, labels = eval_pred
        if isinstance(preds, tuple):
            preds = preds[0]
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)
        result = rouge.compute(
            predictions=decoded_preds, references=decoded_labels, use_stemmer=True
        )
        return {k: round(v, 4) for k, v in result.items()}

    return compute_metrics


def train(
    train_records: List[Tuple],
    val_records: List[Tuple],
    output_dir: str = "./checkpoints",
    model_name: str = "facebook/bart-base",
    num_epochs: int = 3,
    batch_size: int = 2,
    warmup_steps: int = 200,
    fp16: bool = False,
):
    print(f"Loading model: {model_name}")
    tokenizer = BartTokenizer.from_pretrained(model_name)
    model = BartForConditionalGeneration.from_pretrained(model_name)

    raw_ds = _build_hf_dataset(train_records, val_records)
    tokenized_ds = raw_ds.map(
        lambda ex: _preprocess(ex, tokenizer),
        batched=True,
        remove_columns=["document", "summary"],
    )

    collator = DataCollatorForSeq2Seq(tokenizer, model=model, pad_to_multiple_of=8)

    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        warmup_steps=warmup_steps,
        weight_decay=0.01,
        logging_dir=os.path.join(output_dir, "logs"),
        logging_steps=50,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        predict_with_generate=True,
        generation_max_length=MAX_TARGET_LEN,
        fp16=fp16,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=tokenized_ds["train"],
        eval_dataset=tokenized_ds["validation"],
        tokenizer=tokenizer,
        data_collator=collator,
        compute_metrics=_make_compute_metrics(tokenizer),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    print(f"Training on {len(raw_ds['train'])} samples...")
    trainer.train()
    trainer.save_model(output_dir)
    tokenizer.save_pretrained(output_dir)
    print(f"Model saved → {output_dir}")
