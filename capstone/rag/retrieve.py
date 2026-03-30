"""
Retrieve top-k chunks from the local index.
"""

from pathlib import Path
from typing import List, Dict, Any
import sys
import numpy as np
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from capstone.rag.index import load_index, build_index


def ensure_index(base: Path) -> Dict[str, Any]:
    index_path = base / "rag" / "index.npz"
    meta_path = base / "rag" / "metadata.json"
    if not index_path.exists() or not meta_path.exists():
        build_index(base / "docs", index_path, meta_path)
    return load_index(index_path, meta_path)


def search(query: str, top_k: int = 3) -> List[Dict[str, Any]]:
    base = Path(__file__).resolve().parents[1]
    store = ensure_index(base)

    model = SentenceTransformer(store["model"] or "all-MiniLM-L6-v2")
    q = model.encode([query], normalize_embeddings=True)[0]

    embeddings = store["embeddings"]
    scores = np.dot(embeddings, q)

    top_idx = scores.argsort()[::-1][:top_k]
    results = []
    for idx in top_idx:
        chunk = store["chunks"][int(idx)]
        results.append({
            "doc_id": chunk["doc_id"],
            "chunk_id": chunk["chunk_id"],
            "text": chunk["text"],
            "score": float(scores[int(idx)]),
        })
    return results


def main() -> None:
    query = "What is the main KPI?"
    results = search(query, top_k=3)
    for r in results:
        print(r["doc_id"], r["score"], r["text"][:80])


if __name__ == "__main__":
    main()
