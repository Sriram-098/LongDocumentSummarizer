"""
dataset.py
==========
PyTorch Dataset for seq2seq fine-tuning of BART on patent summarization.

Input  : patent description (truncated to max_input_len tokens)
Target : patent abstract    (truncated to max_target_len tokens)
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizerBase

Record = Tuple[str, str, str]  # (pub_num, description, abstract)


class PatentSumDataset(Dataset):
    """
    Tokenised dataset for BART seq2seq summarization training.

    Args:
        records:        List of (pub_num, description, abstract) tuples.
        tokenizer:      Pre-loaded HuggingFace tokenizer.
        max_input_len:  Max tokens for the source (description) side.
        max_target_len: Max tokens for the target (abstract) side.
    """

    def __init__(
        self,
        records: List[Record],
        tokenizer: PreTrainedTokenizerBase,
        max_input_len: int = 1024,
        max_target_len: int = 256,
    ) -> None:
        self.tokenizer = tokenizer
        self.max_input_len = max_input_len
        self.max_target_len = max_target_len

        # Store only what we need (skip publication_number for indexing)
        self.descriptions: List[str] = [r[1] for r in records]
        self.abstracts: List[str] = [r[2] for r in records]

    def __len__(self) -> int:
        return len(self.descriptions)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        source = self.descriptions[idx]
        target = self.abstracts[idx]

        # Tokenise source
        model_inputs = self.tokenizer(
            source,
            max_length=self.max_input_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )

        # Tokenise target inside tokenizer context so BOS/EOS are handled
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                target,
                max_length=self.max_target_len,
                padding="max_length",
                truncation=True,
                return_tensors="pt",
            )

        label_ids = labels["input_ids"].squeeze(0)  # (max_target_len,)

        # Replace padding token id with -100 so CrossEntropy ignores it
        pad_id = self.tokenizer.pad_token_id
        label_ids[label_ids == pad_id] = -100

        return {
            "input_ids":      model_inputs["input_ids"].squeeze(0),
            "attention_mask": model_inputs["attention_mask"].squeeze(0),
            "labels":         label_ids,
        }
