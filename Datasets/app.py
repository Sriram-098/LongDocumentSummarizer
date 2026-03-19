"""
Gradio UI for RAG-based Hierarchical Patent Summarizer.

Run:
    python Datasets/app.py
    python Datasets/app.py --model_path ./checkpoints   # use fine-tuned model
    python Datasets/app.py --device 0                   # use GPU
"""

import argparse
import os
import sys

import gradio as gr

# Ensure Datasets/ is on path when running from repo root
sys.path.insert(0, os.path.dirname(__file__))

from rag_summarizer import RAGSummarizationPipeline

# ---------------------------------------------------------------------------
# Global pipeline instance (loaded once)
# ---------------------------------------------------------------------------
pipeline: RAGSummarizationPipeline = None


def init_pipeline(model_path: str = None, device: int = -1):
    global pipeline
    pipeline = RAGSummarizationPipeline(model_path=model_path, device=device)


# ---------------------------------------------------------------------------
# Gradio handler functions
# ---------------------------------------------------------------------------

def handle_upload(file, top_k: int):
    """Index the uploaded file and return a status message."""
    if file is None:
        return "No file uploaded.", gr.update(interactive=False)
    try:
        num_docs, num_chunks = pipeline.index_file(file.name)
        msg = f"Indexed {num_docs} document(s) → {num_chunks} chunks. Ready to summarize."
        return msg, gr.update(interactive=True)
    except Exception as e:
        return f"Error indexing file: {e}", gr.update(interactive=False)


def handle_summarize(query: str, top_k: int):
    """Run RAG + hierarchical summarization and format output."""
    if not query.strip():
        return "Please enter a query.", "", ""

    try:
        result = pipeline.summarize(query=query.strip(), top_k=int(top_k))
    except RuntimeError as e:
        return str(e), "", ""
    except Exception as e:
        return f"Error during summarization: {e}", "", ""

    # Format retrieved chunks
    chunks_text = ""
    for i, c in enumerate(result["retrieved_chunks"]):
        chunks_text += f"[{i+1}] {c['doc_id']}  (score: {c['score']})\n{c['text']}\n\n"

    # Format chunk summaries
    chunk_summaries_text = ""
    for i, s in enumerate(result["chunk_summaries"]):
        chunk_summaries_text += f"[{i+1}] {s}\n\n"

    final = result["final_summary"]
    return chunks_text.strip(), chunk_summaries_text.strip(), final


# ---------------------------------------------------------------------------
# UI layout
# ---------------------------------------------------------------------------

def build_ui():
    with gr.Blocks(
        title="Patent RAG Summarizer",
        theme=gr.themes.Soft(),
        css=".gr-button-primary { background: #2563eb !important; }",
    ) as demo:

        gr.Markdown(
            """
            # Patent Hierarchical Summarizer (RAG)
            Upload a patent file, enter a query, and get a structured abstractive summary.
            Supports `.txt`, `.pdf`, `.jsonl`, `.json`
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown("### 1. Upload File")
                file_input = gr.File(
                    label="Upload patent file",
                    file_types=[".txt", ".pdf", ".jsonl", ".json"],
                )
                top_k_slider = gr.Slider(
                    minimum=1, maximum=10, value=5, step=1,
                    label="Top-K chunks to retrieve",
                )
                upload_btn = gr.Button("Index File", variant="primary")
                upload_status = gr.Textbox(
                    label="Index Status", interactive=False, lines=2
                )

                gr.Markdown("### 2. Enter Query")
                query_input = gr.Textbox(
                    label="Query",
                    placeholder="e.g. fuel cell membrane electrode assembly",
                    lines=2,
                )
                summarize_btn = gr.Button(
                    "Summarize", variant="primary", interactive=False
                )

            with gr.Column(scale=2):
                gr.Markdown("### Results")

                with gr.Accordion("Retrieved Chunks", open=False):
                    retrieved_output = gr.Textbox(
                        label="Top-K Retrieved Chunks",
                        lines=10,
                        interactive=False,
                    )

                with gr.Accordion("Chunk-Level Summaries (Level 1)", open=True):
                    chunk_summary_output = gr.Textbox(
                        label="Per-Chunk Summaries",
                        lines=8,
                        interactive=False,
                    )

                gr.Markdown("#### Final Hierarchical Summary")
                final_output = gr.Textbox(
                    label="Final Summary",
                    lines=6,
                    interactive=False,
                )

        # Wire up events
        upload_btn.click(
            fn=handle_upload,
            inputs=[file_input, top_k_slider],
            outputs=[upload_status, summarize_btn],
        )

        summarize_btn.click(
            fn=handle_summarize,
            inputs=[query_input, top_k_slider],
            outputs=[retrieved_output, chunk_summary_output, final_output],
        )

        gr.Markdown(
            """
            ---
            **How it works:**
            1. Your file is chunked into overlapping 200-word windows and embedded with `all-MiniLM-L6-v2`.
            2. FAISS retrieves the top-K most relevant chunks for your query.
            3. Each chunk is summarized individually (Level 1).
            4. All chunk summaries are merged into a final abstract (Level 2) using BART.
            """
        )

    return demo


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default=None, help="Path to fine-tuned checkpoint")
    parser.add_argument("--device", type=int, default=-1, help="-1=CPU, 0=GPU")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true", help="Create public Gradio link")
    args = parser.parse_args()

    print("Initializing pipeline...")
    init_pipeline(model_path=args.model_path, device=args.device)

    demo = build_ui()
    demo.launch(server_port=args.port, share=args.share)
