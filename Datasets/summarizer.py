"""
Hierarchical abstractive summarizer for patent descriptions.

Two-level hierarchy:
  Level 1 — summarize each retrieved chunk independently
  Level 2 — combine chunk summaries into a final document-level summary

Now supports loading a locally fine-tuned checkpoint via ``model_path``.
"""

import os
from typing import List, Optional
from transformers import pipeline, Pipeline

SUMMARIZER_MODEL = "facebook/bart-base"

# Token limits for BART
CHUNK_MAX_INPUT = 1024
CHUNK_SUMMARY_MAX = 150
CHUNK_SUMMARY_MIN = 40

DOC_MAX_INPUT = 1024
DOC_SUMMARY_MAX = 256
DOC_SUMMARY_MIN = 80


class HierarchicalSummarizer:
    """
    Uses a BART-based seq2seq model in a two-pass hierarchical fashion:
      1. Summarize each chunk individually.
      2. Concatenate chunk summaries and produce a final abstract-style summary.

    If a local ``model_path`` is given (e.g. ``./train/outputs/best``), the
    fine-tuned checkpoint is loaded from disk.  Otherwise the default
    HuggingFace model (``model_name``) is used.
    """

    def __init__(
        self,
        model_name: str = SUMMARIZER_MODEL,
        model_path: Optional[str] = None,
        device: int = -1,
    ):
        """
        Args:
            model_name: HuggingFace model identifier (fallback when model_path
                        is not provided).
            model_path: Path to a locally fine-tuned checkpoint directory.
                        When set, this takes priority over model_name.
            device:     -1 for CPU, 0+ for GPU index.
        """
        source = model_path if (model_path and os.path.isdir(model_path)) else model_name
        if model_path and not os.path.isdir(model_path):
            print(
                f"[HierarchicalSummarizer] WARNING: model_path '{model_path}' not found. "
                f"Falling back to '{model_name}'."
            )
        print(f"[HierarchicalSummarizer] Loading model from: {source}")

        self.pipe: Pipeline = pipeline(
            "summarization",
            model=source,
            tokenizer=source,
            device=device,
        )

    def _truncate_to_tokens(self, text: str, max_tokens: int = CHUNK_MAX_INPUT) -> str:
        """Rough word-level truncation to stay within model token limits."""
        words = text.split()
        # ~0.75 words per token is a safe estimate for BART
        limit = int(max_tokens * 0.75)
        return " ".join(words[:limit])

    def summarize_chunks(self, chunks: List[str]) -> List[str]:
        """Level-1: produce a short summary for each chunk."""
        chunk_summaries = []
        for chunk in chunks:
            truncated = self._truncate_to_tokens(chunk, CHUNK_MAX_INPUT)
            result = self.pipe(
                truncated,
                max_length=CHUNK_SUMMARY_MAX,
                min_length=CHUNK_SUMMARY_MIN,
                do_sample=False,
            )
            chunk_summaries.append(result[0]["summary_text"])
        return chunk_summaries

    def summarize_document(self, chunk_summaries: List[str]) -> str:
        """Level-2: merge chunk summaries into a final patent abstract."""
        combined = " ".join(chunk_summaries)
        truncated = self._truncate_to_tokens(combined, DOC_MAX_INPUT)
        result = self.pipe(
            truncated,
            max_length=DOC_SUMMARY_MAX,
            min_length=DOC_SUMMARY_MIN,
            do_sample=False,
        )
        return result[0]["summary_text"]

    def summarize(self, chunks: List[str]) -> dict:
        """
        Full hierarchical summarization pipeline.

        Returns:
            {
              "chunk_summaries": [...],
              "final_summary": "..."
            }
        """
        chunk_summaries = self.summarize_chunks(chunks)
        final_summary = self.summarize_document(chunk_summaries)
        return {
            "chunk_summaries": chunk_summaries,
            "final_summary": final_summary,
        }
