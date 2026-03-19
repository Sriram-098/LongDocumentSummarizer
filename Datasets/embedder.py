"""Chunk patent descriptions and embed them for RAG retrieval."""

from typing import List, Tuple
import numpy as np
from sentence_transformers import SentenceTransformer

# Default chunk size in words
DEFAULT_CHUNK_SIZE = 200
DEFAULT_OVERLAP = 50
EMBED_MODEL = "all-MiniLM-L6-v2"


def chunk_text(text: str, chunk_size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> List[str]:
    """Split text into overlapping word-level chunks."""
    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start += chunk_size - overlap
    return chunks


class PatentEmbedder:
    """Embeds patent description chunks using a sentence-transformer model."""

    def __init__(self, model_name: str = EMBED_MODEL):
        self.model = SentenceTransformer(model_name)

    def embed_chunks(self, chunks: List[str]) -> np.ndarray:
        """Return (N, D) float32 embedding matrix for a list of text chunks."""
        return self.model.encode(chunks, convert_to_numpy=True, show_progress_bar=False)

    def embed_query(self, query: str) -> np.ndarray:
        """Return (D,) embedding for a single query string."""
        return self.model.encode([query], convert_to_numpy=True)[0]
