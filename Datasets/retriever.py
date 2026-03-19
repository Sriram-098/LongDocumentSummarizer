"""FAISS-based retriever for RAG over patent description chunks."""

from typing import List, Tuple
import numpy as np
import faiss

from embedder import PatentEmbedder, chunk_text


class PatentRetriever:
    """
    Builds a FAISS index over chunked patent descriptions and retrieves
    the top-k most relevant chunks for a given query.
    """

    def __init__(self, embedder: PatentEmbedder):
        self.embedder = embedder
        self.index: faiss.Index = None
        self.chunks: List[str] = []
        self.chunk_to_doc: List[int] = []   # maps chunk idx -> document idx
        self.doc_ids: List[str] = []        # publication numbers

    def build_index(self, documents: List[Tuple[str, str]]):
        """
        Build FAISS index from a list of (publication_number, description) tuples.
        """
        all_chunks = []
        all_chunk_to_doc = []

        for doc_idx, (pub_num, description) in enumerate(documents):
            self.doc_ids.append(pub_num)
            chunks = chunk_text(description)
            all_chunks.extend(chunks)
            all_chunk_to_doc.extend([doc_idx] * len(chunks))

        self.chunks = all_chunks
        self.chunk_to_doc = all_chunk_to_doc

        embeddings = self.embedder.embed_chunks(all_chunks)
        dim = embeddings.shape[1]

        self.index = faiss.IndexFlatIP(dim)  # inner product (cosine after norm)
        faiss.normalize_L2(embeddings)
        self.index.add(embeddings)
        print(f"Index built: {len(all_chunks)} chunks from {len(documents)} documents.")

    def retrieve(self, query: str, top_k: int = 5) -> List[Tuple[str, str, float]]:
        """
        Retrieve top-k chunks relevant to the query.
        Returns list of (publication_number, chunk_text, score).
        """
        q_emb = self.embedder.embed_query(query).reshape(1, -1).astype(np.float32)
        faiss.normalize_L2(q_emb)
        scores, indices = self.index.search(q_emb, top_k)

        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx == -1:
                continue
            doc_idx = self.chunk_to_doc[idx]
            results.append((self.doc_ids[doc_idx], self.chunks[idx], float(score)))
        return results
