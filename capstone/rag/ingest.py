"""
Build the local RAG index.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from capstone.rag.index import build_index


def main() -> None:
    base = Path(__file__).resolve().parents[1]
    docs_dir = base / "docs"
    index_path = base / "rag" / "index.npz"
    meta_path = base / "rag" / "metadata.json"

    build_index(docs_dir, index_path, meta_path)
    print("index built:", index_path)


if __name__ == "__main__":
    main()
