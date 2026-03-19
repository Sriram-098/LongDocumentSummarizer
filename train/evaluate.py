"""
evaluate.py
===========
Stand-alone ROUGE evaluation of a fine-tuned BART checkpoint on the
held-out test split (or any BigPatent JSONL file).

Usage:
    # Evaluate a fine-tuned checkpoint
    python evaluate.py --model_path ./outputs/best --data path/to/bigpatent.jsonl

    # Use the default HuggingFace model (no fine-tuning)
    python evaluate.py --data path/to/bigpatent.jsonl

    # Smoke test with synthetic data
    python evaluate.py --smoke_test

Outputs:
    - ROUGE-1 / ROUGE-2 / ROUGE-L scores printed to stdout
    - Optional predictions saved to --pred_output (JSONL)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

import numpy as np
import torch
import evaluate as hf_evaluate
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "Datasets"))
from data_loader import load_jsonl, load_synthetic, split_dataset


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

DEFAULT_MODEL = "facebook/bart-base"


def generate_summaries(
    model,
    tokenizer,
    descriptions: List[str],
    max_input_len: int = 1024,
    max_target_len: int = 256,
    num_beams: int = 4,
    batch_size: int = 4,
    device: str = "cpu",
) -> List[str]:
    """Generate summaries for a list of descriptions in batches."""
    model.eval()
    model.to(device)
    all_summaries = []

    for start in range(0, len(descriptions), batch_size):
        batch_texts = descriptions[start: start + batch_size]
        inputs = tokenizer(
            batch_texts,
            max_length=max_input_len,
            padding=True,
            truncation=True,
            return_tensors="pt",
        ).to(device)

        with torch.no_grad():
            output_ids = model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_target_len,
                num_beams=num_beams,
                length_penalty=2.0,
                early_stopping=True,
            )

        decoded = tokenizer.batch_decode(output_ids, skip_special_tokens=True)
        all_summaries.extend(decoded)

        if (start // batch_size + 1) % 5 == 0 or start + batch_size >= len(descriptions):
            print(
                f"  Generated {min(start + batch_size, len(descriptions))}"
                f"/{len(descriptions)} summaries ..."
            )

    return all_summaries


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Evaluate BART summarizer with ROUGE")
    parser.add_argument("--model_path", default=None,
                        help="Path to fine-tuned checkpoint dir (or HF model name). "
                             f"Defaults to '{DEFAULT_MODEL}'.")
    parser.add_argument("--data",       default=None,  help="Path to BigPatent JSONL")
    parser.add_argument("--max_docs",   type=int, default=5_000,
                        help="Max docs to load from JSONL")
    parser.add_argument("--test_only",  action="store_true",
                        help="Evaluate only on the 5%% test split (default: all docs)")
    parser.add_argument("--max_input_len",  type=int, default=1024)
    parser.add_argument("--max_target_len", type=int, default=256)
    parser.add_argument("--num_beams",  type=int, default=4)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--pred_output", default=None,
                        help="If set, save predictions to this JSONL file")
    parser.add_argument("--smoke_test", action="store_true",
                        help="Quick test with synthetic data")
    args = parser.parse_args()

    # ---- Device ------------------------------------------------------------
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[evaluate] Device: {device}")

    # ---- Data --------------------------------------------------------------
    if args.smoke_test:
        records = load_synthetic()
        eval_records = records
        print("[evaluate] Smoke test: evaluating on synthetic data")
    elif args.data and os.path.exists(args.data):
        records = load_jsonl(args.data, max_docs=args.max_docs)
        if args.test_only:
            _, _, eval_records = split_dataset(records)
        else:
            eval_records = records
    else:
        print("[evaluate] No data provided — using synthetic fallback.")
        eval_records = load_synthetic()

    descriptions = [r[1] for r in eval_records]
    references   = [r[2] for r in eval_records]
    pub_nums     = [r[0] for r in eval_records]
    print(f"[evaluate] Evaluation set size: {len(eval_records)}")

    # ---- Model & Tokenizer -------------------------------------------------
    model_name_or_path = args.model_path or DEFAULT_MODEL
    print(f"[evaluate] Loading model: {model_name_or_path}")
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name_or_path)

    # ---- Generate ----------------------------------------------------------
    print("[evaluate] Generating summaries ...")
    predictions = generate_summaries(
        model=model,
        tokenizer=tokenizer,
        descriptions=descriptions,
        max_input_len=args.max_input_len,
        max_target_len=args.max_target_len,
        num_beams=args.num_beams,
        batch_size=args.batch_size,
        device=device,
    )

    # ---- ROUGE -------------------------------------------------------------
    rouge = hf_evaluate.load("rouge")
    decoded_preds  = ["\n".join(p.strip().split(". ")) for p in predictions]
    decoded_labels = ["\n".join(r.strip().split(". ")) for r in references]

    results = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True,
    )

    print("\n" + "=" * 50)
    print(f"  ROUGE Results  (n={len(eval_records)})")
    print("=" * 50)
    for k in ["rouge1", "rouge2", "rougeL", "rougeLsum"]:
        if k in results:
            print(f"  {k:12s}: {results[k] * 100:.2f}")
    print("=" * 50)

    # ---- Save predictions --------------------------------------------------
    if args.pred_output:
        os.makedirs(os.path.dirname(os.path.abspath(args.pred_output)), exist_ok=True)
        with open(args.pred_output, "w", encoding="utf-8") as fh:
            for pub, pred, ref in zip(pub_nums, predictions, references):
                fh.write(json.dumps({
                    "publication_number": pub,
                    "prediction": pred,
                    "reference":  ref,
                }) + "\n")
        print(f"[evaluate] Predictions saved to: {args.pred_output}")


if __name__ == "__main__":
    main()
