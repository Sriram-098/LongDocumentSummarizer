"""
End-to-end RAG pipeline for hierarchical abstractive patent summarization.

Usage:
    python pipeline.py --query "fuel cell membrane electrode assembly" --top_k 5

The pipeline:
  1. Loads a small sample of BigPatent data (or a local JSONL file).
  2. Builds a FAISS retrieval index over chunked patent descriptions.
  3. Retrieves the top-k most relevant chunks for the query.
  4. Runs hierarchical abstractive summarization on the retrieved chunks.
  5. Prints chunk-level summaries and the final merged summary.
"""

import argparse
import json
import os
from typing import List, Tuple

from embedder import PatentEmbedder, chunk_text
from retriever import PatentRetriever
from summarizer import HierarchicalSummarizer


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_from_jsonl(path: str, max_docs: int = 500) -> List[Tuple[str, str, str]]:
    """
    Load patents from a JSONL file where each line has:
      {"publication_number": "...", "description": "...", "abstract": "..."}

    Returns list of (publication_number, description, abstract).
    """
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_docs:
                break
            obj = json.loads(line.strip())
            records.append((
                obj.get("publication_number", f"doc_{i}"),
                obj.get("description", ""),
                obj.get("abstract", ""),
            ))
    print(f"Loaded {len(records)} patents from {path}")
    return records


def load_sample_data() -> List[Tuple[str, str, str]]:
    """Fallback: tiny synthetic sample for smoke-testing without a real dataset."""
    return [
        (
            "US-SAMPLE-001",
            (
                "A fuel cell membrane electrode assembly comprising a proton exchange "
                "membrane sandwiched between an anode catalyst layer and a cathode "
                "catalyst layer. The anode catalyst layer includes platinum nanoparticles "
                "dispersed on carbon support. The cathode catalyst layer includes a "
                "platinum-cobalt alloy catalyst. Gas diffusion layers are placed on the "
                "outer surfaces of the catalyst layers to facilitate reactant gas transport. "
                "The membrane is a perfluorosulfonic acid polymer with high proton "
                "conductivity and low gas crossover. Operating temperature range is "
                "60-80 degrees Celsius with humidified hydrogen and air streams."
            ),
            "A membrane electrode assembly for a proton exchange membrane fuel cell.",
        ),
        (
            "US-SAMPLE-002",
            (
                "A lithium-ion battery comprising a graphite anode, a lithium cobalt oxide "
                "cathode, and a liquid electrolyte containing lithium hexafluorophosphate "
                "dissolved in a mixture of ethylene carbonate and dimethyl carbonate. "
                "A polyethylene separator prevents direct contact between the electrodes "
                "while allowing lithium ion transport. The battery exhibits a nominal "
                "voltage of 3.6 volts and a specific energy of 150 Wh/kg. Cycle life "
                "exceeds 500 charge-discharge cycles at 80% depth of discharge. "
                "Thermal management is achieved through an aluminum heat spreader."
            ),
            "A lithium-ion battery with improved cycle life and energy density.",
        ),
    ]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def run_pipeline(
    query: str,
    data_path: str = None,
    top_k: int = 5,
    max_docs: int = 500,
    device: int = -1,
    model_path: str = None,
):
    # 1. Load data
    if data_path and os.path.exists(data_path):
        records = load_from_jsonl(data_path, max_docs=max_docs)
    else:
        print("No data file provided or found — using built-in sample data.")
        records = load_sample_data()

    documents = [(pub, desc) for pub, desc, _ in records]

    # 2. Build retrieval index
    print("Building embedding index...")
    embedder = PatentEmbedder()
    retriever = PatentRetriever(embedder)
    retriever.build_index(documents)

    # 3. Retrieve relevant chunks
    print(f"\nQuery: {query}")
    results = retriever.retrieve(query, top_k=top_k)
    retrieved_chunks = [chunk for _, chunk, _ in results]

    print(f"\nRetrieved {len(retrieved_chunks)} chunks:")
    for i, (pub, chunk, score) in enumerate(results):
        print(f"  [{i+1}] {pub} (score={score:.3f}): {chunk[:80]}...")

    # 4. Hierarchical summarization
    print("\nRunning hierarchical summarization...")
    summarizer = HierarchicalSummarizer(device=device, model_path=model_path)
    output = summarizer.summarize(retrieved_chunks)

    # 5. Print results
    print("\n" + "="*60)
    print("CHUNK-LEVEL SUMMARIES")
    print("="*60)
    for i, s in enumerate(output["chunk_summaries"]):
        print(f"[{i+1}] {s}\n")

    print("="*60)
    print("FINAL HIERARCHICAL SUMMARY")
    print("="*60)
    print(output["final_summary"])

    return output


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BigPatent RAG Hierarchical Summarizer")
    parser.add_argument("--query", type=str, required=True, help="Query string for retrieval")
    parser.add_argument("--data", type=str, default=None, help="Path to JSONL patent data file")
    parser.add_argument("--top_k", type=int, default=5, help="Number of chunks to retrieve")
    parser.add_argument("--max_docs", type=int, default=500, help="Max documents to index")
    parser.add_argument("--device", type=int, default=-1, help="-1=CPU, 0=GPU")
    parser.add_argument(
        "--model_path",
        type=str,
        default=None,
        help="Path to fine-tuned checkpoint dir (e.g. ../train/outputs/best). "
             "If omitted, the default HuggingFace model is used.",
    )
    args = parser.parse_args()

    run_pipeline(
        query=args.query,
        data_path=args.data,
        top_k=args.top_k,
        max_docs=args.max_docs,
        device=args.device,
        model_path=args.model_path,
    )
