"""
Unified RAG + Hierarchical Summarizer.
Used by the Gradio app to process uploaded files.
"""

import json
import os
from typing import List, Tuple

from embedder import PatentEmbedder, chunk_text
from retriever import PatentRetriever
from summarizer import HierarchicalSummarizer

# Try to import PDF support
try:
    import fitz  # PyMuPDF
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False


def _extract_text_from_pdf(path: str) -> str:
    if not PDF_SUPPORT:
        raise ImportError("PyMuPDF not installed. Run: pip install pymupdf")
    doc = fitz.open(path)
    return "\n".join(page.get_text() for page in doc)


def _load_file(path: str) -> List[Tuple[str, str, str]]:
    """
    Parse uploaded file into list of (id, description, abstract).
    Supports: .txt, .pdf, .jsonl, .json
    """
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        text = _extract_text_from_pdf(path)
        return [("uploaded_pdf", text, "")]

    if ext == ".txt":
        with open(path, "r", encoding="utf-8") as f:
            text = f.read()
        return [("uploaded_txt", text, "")]

    if ext in (".jsonl",):
        records = []
        with open(path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                obj = json.loads(line.strip())
                records.append((
                    obj.get("publication_number", f"doc_{i}"),
                    obj.get("description", obj.get("text", "")),
                    obj.get("abstract", obj.get("summary", "")),
                ))
        return records

    if ext == ".json":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, list):
            return [
                (
                    d.get("publication_number", f"doc_{i}"),
                    d.get("description", d.get("text", "")),
                    d.get("abstract", d.get("summary", "")),
                )
                for i, d in enumerate(data)
            ]
        # single object
        return [("doc_0", data.get("description", ""), data.get("abstract", ""))]

    raise ValueError(f"Unsupported file type: {ext}")


class RAGSummarizationPipeline:
    """
    Full pipeline:
      1. Parse uploaded file
      2. Chunk + embed descriptions
      3. FAISS retrieval for query
      4. Hierarchical BART summarization
    """

    def __init__(self, model_path: str = None, device: int = -1):
        """
        Args:
            model_path: path to fine-tuned checkpoint, or None to use default BART.
            device: -1 CPU, 0+ GPU
        """
        self.embedder = PatentEmbedder()
        self.retriever = PatentRetriever(self.embedder)
        self.summarizer = HierarchicalSummarizer(
            model_name=model_path if model_path and os.path.exists(model_path)
            else "facebook/bart-large-cnn",
            device=device,
        )
        self._indexed = False

    def index_file(self, file_path: str) -> Tuple[int, int]:
        """Parse and index a file. Returns (num_docs, num_chunks)."""
        records = _load_file(file_path)
        documents = [(pub, desc) for pub, desc, _ in records if desc.strip()]
        self.retriever.build_index(documents)
        self._indexed = True
        total_chunks = len(self.retriever.chunks)
        return len(documents), total_chunks

    def summarize(self, query: str, top_k: int = 5) -> dict:
        """
        Retrieve top-k chunks for query and run hierarchical summarization.
        Returns dict with chunk_summaries, final_summary, retrieved_chunks.
        """
        if not self._indexed:
            raise RuntimeError("No file indexed yet. Upload a file first.")

        results = self.retriever.retrieve(query, top_k=top_k)
        if not results:
            return {
                "retrieved_chunks": [],
                "chunk_summaries": [],
                "final_summary": "No relevant content found for this query.",
            }

        retrieved_chunks = [chunk for _, chunk, _ in results]
        retrieved_meta = [(pub, score) for pub, _, score in results]

        output = self.summarizer.summarize(retrieved_chunks)
        output["retrieved_chunks"] = [
            {"doc_id": pub, "score": round(score, 3), "text": chunk[:300] + "..."}
            for (pub, score), chunk in zip(retrieved_meta, retrieved_chunks)
        ]
        return output
