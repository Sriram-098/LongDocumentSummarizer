"""
Data loading utilities.
Handles: local JSONL/JSON/TXT/PDF and tensorflow-datasets BigPatent.
"""

import json
import os
from typing import List, Tuple

from patent_rag.data.preprocessor import clean_description, clean_abstract

Record = Tuple[str, str, str]   # (publication_number, description, abstract)


# ---------------------------------------------------------------------------
# File-based loaders
# ---------------------------------------------------------------------------

def _load_txt(path: str) -> List[Record]:
    with open(path, "r", encoding="utf-8") as f:
        return [("uploaded_txt", f.read(), "")]


def _load_pdf(path: str) -> List[Record]:
    try:
        import fitz
    except ImportError:
        raise ImportError("Install PyMuPDF: pip install pymupdf")
    doc = fitz.open(path)
    text = "\n".join(page.get_text() for page in doc)
    return [("uploaded_pdf", text, "")]


def _load_jsonl(path: str, max_docs: int = None) -> List[Record]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_docs and i >= max_docs:
                break
            obj = json.loads(line.strip())
            records.append((
                obj.get("publication_number", f"doc_{i}"),
                obj.get("description", obj.get("text", "")),
                obj.get("abstract", obj.get("summary", "")),
            ))
    return records


def _load_json(path: str) -> List[Record]:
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
    return [("doc_0", data.get("description", ""), data.get("abstract", ""))]


def load_file(path: str, max_docs: int = None) -> List[Record]:
    """Load and clean records from an uploaded file."""
    ext = os.path.splitext(path)[1].lower()
    loaders = {
        ".txt": lambda: _load_txt(path),
        ".pdf": lambda: _load_pdf(path),
        ".jsonl": lambda: _load_jsonl(path, max_docs),
        ".json": lambda: _load_json(path),
    }
    if ext not in loaders:
        raise ValueError(f"Unsupported file type: {ext}. Use .txt .pdf .jsonl .json")

    raw = loaders[ext]()
    return [
        (pub, clean_description(desc), clean_abstract(abst))
        for pub, desc, abst in raw
        if desc.strip()
    ]


# ---------------------------------------------------------------------------
# TensorFlow Datasets loader
# ---------------------------------------------------------------------------

def load_bigpatent_tfds(
    split: str = "train",
    cpc: str = "a",
    max_samples: int = 5000,
) -> List[Record]:
    """Stream BigPatent from tensorflow-datasets."""
    import tensorflow_datasets as tfds

    ds = tfds.load(
        f"big_patent/{cpc}",
        split=f"{split}[:{max_samples}]",
        as_supervised=True,
    )
    records = []
    for desc, abst in ds:
        records.append((
            f"{cpc}_{len(records)}",
            clean_description(desc.numpy().decode("utf-8")),
            clean_abstract(abst.numpy().decode("utf-8")),
        ))
    return records
