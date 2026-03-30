"""
Simple local RAG index using sentence-transformers.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Any
import json
import os
import numpy as np
from sentence_transformers import SentenceTransformer


@dataclass
class Chunk:
    doc_id: str
    chunk_id: int
    text: str


def load_docs(docs_dir: Path) -> List[Chunk]:
    chunks: List[Chunk] = []
    for path in sorted(docs_dir.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        doc_id = path.stem
        parts = [p.strip() for p in text.split("\n\n") if p.strip()]
        for i, part in enumerate(parts):
            chunks.append(Chunk(doc_id=doc_id, chunk_id=i, text=part))
    return chunks


def build_index(docs_dir: Path, index_path: Path, meta_path: Path, model_name: str | None = None) -> None:
    model_name = model_name or os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
    chunks = load_docs(docs_dir)
    model = SentenceTransformer(model_name)
    embeddings = model.encode([c.text for c in chunks], normalize_embeddings=True)

    np.savez_compressed(index_path, embeddings=embeddings)

    meta = {
        "model": model_name,
        "chunks": [c.__dict__ for c in chunks],
    }
    meta_path.write_text(json.dumps(meta, indent=2))


def load_index(index_path: Path, meta_path: Path) -> Dict[str, Any]:
    data = np.load(index_path)
    embeddings = data["embeddings"]
    meta = json.loads(meta_path.read_text())
    chunks = meta["chunks"]
    return {"embeddings": embeddings, "chunks": chunks, "model": meta.get("model")}
