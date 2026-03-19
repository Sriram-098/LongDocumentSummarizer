"""Query the FAISS index and return top-k relevant chunks."""

from typing import List, Tuple

import faiss
import numpy as np

from patent_rag.rag.indexer import PatentIndex

RetrievedChunk = Tuple[str, str, float]   # (doc_id, chunk_text, score)


class Retriever:
    def __init__(self, index: PatentIndex):
        self.index = index

    def retrieve(self, query: str, top_k: int = 5) -> List[RetrievedChunk]:
        """Return top-k (doc_id, chunk_text, score) for a query."""
        if not self.index.is_built:
            raise RuntimeError("Index is empty. Build or load an index first.")

        q_emb = self.index.embedder.embed_query(query).reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            doc_idx = self.index.chunk_to_doc[idx]
            results.append((
                self.index.doc_ids[doc_idx],
                self.index.chunks[idx],
                float(score),
            ))
        return results
