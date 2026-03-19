"""
Two-level hierarchical abstractive summarizer.

Level 1: summarize each retrieved chunk independently.
Level 2: merge chunk summaries into a final patent abstract.
"""

from typing import List
from transformers import pipeline, Pipeline


class HierarchicalSummarizer:
    def __init__(
        self,
        model_name: str = "facebook/bart-large-cnn",
        device: int = -1,
        chunk_max_input: int = 1024,
        chunk_summary_max: int = 150,
        chunk_summary_min: int = 40,
        doc_summary_max: int = 256,
        doc_summary_min: int = 80,
    ):
        self.pipe: Pipeline = pipeline(
            "summarization",
            model=model_name,
            tokenizer=model_name,
            device=device,
        )
        self.chunk_max_input = chunk_max_input
        self.chunk_summary_max = chunk_summary_max
        self.chunk_summary_min = chunk_summary_min
        self.doc_summary_max = doc_summary_max
        self.doc_summary_min = doc_summary_min

    def _truncate(self, text: str, max_tokens: int) -> str:
        # ~0.75 words per token is a safe BART estimate
        words = text.split()
        return " ".join(words[: int(max_tokens * 0.75)])

    def summarize_chunks(self, chunks: List[str]) -> List[str]:
        """Level 1 — one summary per chunk."""
        summaries = []
        for chunk in chunks:
            out = self.pipe(
                self._truncate(chunk, self.chunk_max_input),
                max_length=self.chunk_summary_max,
                min_length=self.chunk_summary_min,
                do_sample=False,
            )
            summaries.append(out[0]["summary_text"])
        return summaries

    def summarize_document(self, chunk_summaries: List[str]) -> str:
        """Level 2 — merge chunk summaries into final abstract."""
        combined = self._truncate(" ".join(chunk_summaries), 1024)
        out = self.pipe(
            combined,
            max_length=self.doc_summary_max,
            min_length=self.doc_summary_min,
            do_sample=False,
        )
        return out[0]["summary_text"]

    def summarize(self, chunks: List[str]) -> dict:
        chunk_summaries = self.summarize_chunks(chunks)
        final_summary = self.summarize_document(chunk_summaries)
        return {"chunk_summaries": chunk_summaries, "final_summary": final_summary}
