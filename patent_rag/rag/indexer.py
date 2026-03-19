"""Build, persist, and load a FAISS index over patent chunks."""

import os
import pickle
from typing import List, Tuple

import faiss
import numpy as np

from patent_rag.rag.embedder import Embedder

Record = Tuple[str, str, str]   # (pub_number, description, abstract)


class PatentIndex:
    """
    Wraps a FAISS IndexFlatIP (cosine similarity after L2 norm).
    Stores chunk texts and their doc mappings alongside the index.
    """

    def __init__(self, embedder: Embedder, chunk_size: int = 200, overlap: int = 50):
        self.embedder = embedder
        self.chunk_size = chunk_size
        self.overlap = overlap

        self.index: faiss.Index = None
        self.chunks: List[str] = []
        self.chunk_to_doc: List[int] = []
        self.doc_ids: List[str] = []

    def build(self, records: List[Record]) -> None:
        """Index a list of (pub_number, description, abstract) records."""
        all_chunks, all_map = [], []

        for doc_idx, (pub, desc, _) in enumerate(records):
            self.doc_ids.append(pub)
            chunks = self.embedder.chunk(desc, self.chunk_size, self.overlap)
            all_chunks.extend(chunks)
            all_map.extend([doc_idx] * len(chunks))

        self.chunks = all_chunks
        self.chunk_to_doc = all_map

        embeddings = self.embedder.embed(all_chunks).astype(np.float32)
        faiss.normalize_L2(embeddings)

        self.index = faiss.IndexFlatIP(embeddings.shape[1])
        self.index.add(embeddings)
        print(f"[Index] {len(records)} docs → {len(all_chunks)} chunks indexed.")

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        faiss.write_index(self.index, os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "meta.pkl"), "wb") as f:
            pickle.dump({
                "chunks": self.chunks,
                "chunk_to_doc": self.chunk_to_doc,
                "doc_ids": self.doc_ids,
            }, f)
        print(f"[Index] Saved to {directory}")

    def load(self, directory: str) -> None:
        self.index = faiss.read_index(os.path.join(directory, "index.faiss"))
        with open(os.path.join(directory, "meta.pkl"), "rb") as f:
            meta = pickle.load(f)
        self.chunks = meta["chunks"]
        self.chunk_to_doc = meta["chunk_to_doc"]
        self.doc_ids = meta["doc_ids"]
        print(f"[Index] Loaded {len(self.chunks)} chunks from {directory}")

    @property
    def is_built(self) -> bool:
        return self.index is not None and len(self.chunks) > 0
