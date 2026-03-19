"""
CLI entry point for the Patent RAG Summarizer.

Commands:
    train   — fine-tune BART on BigPatent
    serve   — launch the Gradio UI
    query   — run a one-shot query from the terminal
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))


# ---------------------------------------------------------------------------
# train
# ---------------------------------------------------------------------------

def cmd_train(args):
    from patent_rag.data.loader import load_bigpatent_tfds, load_file
    from patent_rag.summarizer.trainer import train

    if args.train_file and os.path.exists(args.train_file):
        print(f"Loading training data from {args.train_file}")
        train_records = load_file(args.train_file)
        val_records = load_file(args.val_file) if args.val_file else train_records[:200]
    else:
        print(f"Streaming BigPatent/{args.cpc} from tensorflow-datasets...")
        train_records = load_bigpatent_tfds("train", args.cpc, args.max_train_samples)
        val_records = load_bigpatent_tfds("validation", args.cpc, args.max_val_samples)

    train(
        train_records=train_records,
        val_records=val_records,
        output_dir=args.output_dir,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        fp16=args.fp16,
    )


# ---------------------------------------------------------------------------
# serve
# ---------------------------------------------------------------------------

def cmd_serve(args):
    from patent_rag.app.ui import launch
    launch(config_path=args.config, port=args.port, share=args.share)


# ---------------------------------------------------------------------------
# query (CLI one-shot)
# ---------------------------------------------------------------------------

def cmd_query(args):
    import yaml
    from patent_rag.data.loader import load_file
    from patent_rag.rag.embedder import Embedder
    from patent_rag.rag.indexer import PatentIndex
    from patent_rag.rag.retriever import Retriever
    from patent_rag.summarizer.hierarchical import HierarchicalSummarizer

    cfg_path = args.config or os.path.join(os.path.dirname(__file__), "configs", "config.yaml")
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    records = load_file(args.file, max_docs=cfg["data"]["max_docs"])
    embedder = Embedder(cfg["embedding"]["model"])
    index = PatentIndex(embedder, cfg["embedding"]["chunk_size"], cfg["embedding"]["chunk_overlap"])
    index.build(records)

    retriever = Retriever(index)
    results = retriever.retrieve(args.query, top_k=args.top_k)

    model_name = args.model or cfg["model"]["name"]
    summarizer = HierarchicalSummarizer(model_name=model_name, device=cfg["model"]["device"])
    output = summarizer.summarize([c for _, c, _ in results])

    print("\n=== CHUNK SUMMARIES ===")
    for i, s in enumerate(output["chunk_summaries"]):
        print(f"[{i+1}] {s}\n")
    print("=== FINAL SUMMARY ===")
    print(output["final_summary"])


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(prog="patent_rag")
    sub = parser.add_subparsers(dest="command", required=True)

    # train
    p_train = sub.add_parser("train", help="Fine-tune BART on BigPatent")
    p_train.add_argument("--train_file", default=None)
    p_train.add_argument("--val_file", default=None)
    p_train.add_argument("--cpc", default="a", help="BigPatent CPC category")
    p_train.add_argument("--output_dir", default="./checkpoints")
    p_train.add_argument("--epochs", type=int, default=3)
    p_train.add_argument("--batch_size", type=int, default=2)
    p_train.add_argument("--max_train_samples", type=int, default=5000)
    p_train.add_argument("--max_val_samples", type=int, default=500)
    p_train.add_argument("--fp16", action="store_true")

    # serve
    p_serve = sub.add_parser("serve", help="Launch Gradio UI")
    p_serve.add_argument("--config", default=None)
    p_serve.add_argument("--port", type=int, default=7860)
    p_serve.add_argument("--share", action="store_true")

    # query
    p_query = sub.add_parser("query", help="One-shot CLI query")
    p_query.add_argument("--file", required=True, help="Path to patent file")
    p_query.add_argument("--query", required=True, help="Query string")
    p_query.add_argument("--top_k", type=int, default=5)
    p_query.add_argument("--model", default=None, help="Override model path")
    p_query.add_argument("--config", default=None)

    args = parser.parse_args()
    {"train": cmd_train, "serve": cmd_serve, "query": cmd_query}[args.command](args)


if __name__ == "__main__":
    main()
