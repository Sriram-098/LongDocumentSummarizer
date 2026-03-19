"""
Gradio UI — upload a patent file, enter a query, get a hierarchical summary.
"""

import os
import sys

import gradio as gr
import yaml

# Allow running from repo root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from patent_rag.data.loader import load_file
from patent_rag.rag.embedder import Embedder
from patent_rag.rag.indexer import PatentIndex
from patent_rag.rag.retriever import Retriever
from patent_rag.summarizer.hierarchical import HierarchicalSummarizer


# ---------------------------------------------------------------------------
# Load config
# ---------------------------------------------------------------------------

def _load_config(path: str = None) -> dict:
    default = os.path.join(os.path.dirname(__file__), "..", "configs", "config.yaml")
    cfg_path = path or default
    with open(cfg_path) as f:
        return yaml.safe_load(f)


# ---------------------------------------------------------------------------
# App state (one instance per session)
# ---------------------------------------------------------------------------

class AppState:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        emb_cfg = cfg["embedding"]
        self.embedder = Embedder(emb_cfg["model"])
        self.patent_index = PatentIndex(
            self.embedder,
            chunk_size=emb_cfg["chunk_size"],
            overlap=emb_cfg["chunk_overlap"],
        )
        self.retriever = Retriever(self.patent_index)
        self.summarizer = HierarchicalSummarizer(
            model_name=cfg["model"]["name"],
            device=cfg["model"]["device"],
            **{k: v for k, v in cfg["summarization"].items()},
        )

    def index_file(self, file_path: str) -> str:
        records = load_file(file_path, max_docs=self.cfg["data"]["max_docs"])
        if not records:
            return "No valid content found in file."
        self.patent_index.build(records)
        return (
            f"Indexed {len(records)} document(s) → "
            f"{len(self.patent_index.chunks)} chunks. Ready."
        )

    def run(self, query: str, top_k: int) -> tuple:
        results = self.retriever.retrieve(query, top_k=top_k)
        if not results:
            return "No results.", "", "No relevant content found."

        chunks = [c for _, c, _ in results]
        meta = [(pub, score) for pub, _, score in results]

        output = self.summarizer.summarize(chunks)

        retrieved_text = "\n\n".join(
            f"[{i+1}] {pub}  (score: {score:.3f})\n{chunk[:300]}..."
            for i, ((pub, score), chunk) in enumerate(zip(meta, chunks))
        )
        chunk_summaries_text = "\n\n".join(
            f"[{i+1}] {s}" for i, s in enumerate(output["chunk_summaries"])
        )
        return retrieved_text, chunk_summaries_text, output["final_summary"]


# ---------------------------------------------------------------------------
# Build UI
# ---------------------------------------------------------------------------

def build_ui(state: AppState):
    with gr.Blocks(title="Patent RAG Summarizer", theme=gr.themes.Soft()) as demo:

        gr.Markdown(
            "# Patent Hierarchical Summarizer (RAG)\n"
            "Upload a patent file → retrieve relevant chunks → get a structured abstractive summary.\n\n"
            "Supported formats: `.txt` `.pdf` `.jsonl` `.json`"
        )

        with gr.Row():
            # Left panel — controls
            with gr.Column(scale=1):
                gr.Markdown("### Step 1 — Upload & Index")
                file_input = gr.File(
                    label="Patent file",
                    file_types=[".txt", ".pdf", ".jsonl", ".json"],
                )
                top_k = gr.Slider(1, 10, value=5, step=1, label="Top-K chunks")
                index_btn = gr.Button("Index File", variant="primary")
                index_status = gr.Textbox(label="Status", interactive=False, lines=2)

                gr.Markdown("### Step 2 — Query")
                query_box = gr.Textbox(
                    label="Query",
                    placeholder="e.g. proton exchange membrane fuel cell",
                    lines=2,
                )
                summarize_btn = gr.Button("Summarize", variant="primary", interactive=False)

            # Right panel — results
            with gr.Column(scale=2):
                gr.Markdown("### Results")
                with gr.Accordion("Retrieved Chunks", open=False):
                    retrieved_out = gr.Textbox(lines=10, interactive=False, label="")
                with gr.Accordion("Chunk Summaries (Level 1)", open=True):
                    chunk_out = gr.Textbox(lines=8, interactive=False, label="")
                gr.Markdown("#### Final Summary (Level 2)")
                final_out = gr.Textbox(lines=6, interactive=False, label="")

        # Events
        def on_index(file, _top_k):
            if file is None:
                return "No file uploaded.", gr.update(interactive=False)
            try:
                msg = state.index_file(file.name)
                return msg, gr.update(interactive=True)
            except Exception as e:
                return f"Error: {e}", gr.update(interactive=False)

        def on_summarize(query, _top_k):
            if not query.strip():
                return "Enter a query.", "", ""
            try:
                return state.run(query.strip(), int(_top_k))
            except Exception as e:
                return f"Error: {e}", "", ""

        index_btn.click(on_index, [file_input, top_k], [index_status, summarize_btn])
        summarize_btn.click(on_summarize, [query_box, top_k], [retrieved_out, chunk_out, final_out])

        gr.Markdown(
            "---\n"
            "**Pipeline:** chunk (200 words, 50 overlap) → embed (`all-MiniLM-L6-v2`) "
            "→ FAISS cosine retrieval → BART chunk summaries → BART final abstract"
        )

    return demo


def launch(config_path: str = None, port: int = 7860, share: bool = False):
    cfg = _load_config(config_path)
    state = AppState(cfg)
    demo = build_ui(state)
    demo.launch(server_port=port, share=share)
