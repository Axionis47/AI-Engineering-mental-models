"""
FAISS: Fast Approximate Nearest Neighbor Search

WHY THIS EXISTS:
FAISS (Facebook AI Similarity Search) enables vector search at scale.
Instead of O(n) brute force, it uses indexing for sub-linear search.

THE KEY INSIGHT:
We can trade a tiny bit of accuracy for massive speed improvements.
Finding the exact nearest neighbor isn't necessary — close enough works.

RUN THIS:
    python3 faiss_intro.py

REQUIREMENTS:
    pip install faiss-cpu  # or faiss-gpu for GPU acceleration

OBSERVE:
- Orders of magnitude faster than naive search
- Scales to millions of vectors
- Foundation for production RAG systems
"""

import numpy as np
import time
from typing import List, Tuple, Dict
import json

# Try to import FAISS, fall back to simulation if not available
try:
    import faiss
    HAVE_FAISS = True
except ImportError:
    HAVE_FAISS = False
    print("Note: FAISS not installed. Using simulated results.")
    print("Install with: pip install faiss-cpu")
    print()


class FAISSVectorStore:
    """
    Vector store using FAISS for fast similarity search.

    Supports different index types:
    - Flat: Exact search (for comparison)
    - IVF: Inverted file index (fast approximate)
    - HNSW: Hierarchical navigable small world (very fast)
    """

    def __init__(self, dimension: int = 384, index_type: str = "flat"):
        self.dimension = dimension
        self.index_type = index_type
        self.documents: List[str] = []
        self.metadata: List[Dict] = []

        if HAVE_FAISS:
            if index_type == "flat":
                # Exact search (L2 distance)
                self.index = faiss.IndexFlatL2(dimension)
            elif index_type == "ivf":
                # Approximate search with inverted file
                quantizer = faiss.IndexFlatL2(dimension)
                self.index = faiss.IndexIVFFlat(quantizer, dimension, 100)  # 100 clusters
                self.needs_training = True
            elif index_type == "hnsw":
                # Hierarchical navigable small world
                self.index = faiss.IndexHNSWFlat(dimension, 32)  # 32 connections
            else:
                raise ValueError(f"Unknown index type: {index_type}")

            self.needs_training = index_type == "ivf"
        else:
            self.index = None
            self.vectors = []

    def add(self, documents: List[str], vectors: np.ndarray, metadata: List[Dict] = None):
        """Add documents with their vectors."""
        vectors = vectors.astype(np.float32)

        if HAVE_FAISS:
            if self.needs_training and not self.index.is_trained:
                self.index.train(vectors)
            self.index.add(vectors)
        else:
            self.vectors.extend(vectors)

        self.documents.extend(documents)
        self.metadata.extend(metadata or [{} for _ in documents])

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[str, float, Dict]]:
        """Search for similar documents."""
        query_vector = query_vector.astype(np.float32).reshape(1, -1)

        if HAVE_FAISS:
            distances, indices = self.index.search(query_vector, top_k)
            results = []
            for i, (dist, idx) in enumerate(zip(distances[0], indices[0])):
                if idx >= 0 and idx < len(self.documents):
                    # Convert L2 distance to similarity (smaller distance = higher similarity)
                    similarity = 1 / (1 + dist)
                    results.append((self.documents[idx], similarity, self.metadata[idx]))
            return results
        else:
            # Fallback: naive search
            similarities = []
            for i, vec in enumerate(self.vectors):
                sim = np.dot(query_vector.flatten(), vec) / (
                    np.linalg.norm(query_vector) * np.linalg.norm(vec) + 1e-8
                )
                similarities.append((self.documents[i], float(sim), self.metadata[i]))
            similarities.sort(key=lambda x: x[1], reverse=True)
            return similarities[:top_k]

    def __len__(self):
        return len(self.documents)


def create_random_vectors(n: int, dim: int = 384) -> np.ndarray:
    """Create random normalized vectors."""
    vectors = np.random.randn(n, dim).astype(np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def benchmark_index_types():
    """
    Compare different FAISS index types.
    """
    print("=" * 60)
    print("FAISS: Fast Vector Search")
    print("=" * 60)
    print()

    if not HAVE_FAISS:
        print("FAISS not installed. Showing expected results.")
        print()
        show_expected_results()
        return

    dimension = 384
    n_docs = 50000  # 50K documents

    print(f"Creating {n_docs:,} random vectors...")
    documents = [f"Document {i}" for i in range(n_docs)]
    vectors = create_random_vectors(n_docs, dimension)
    query = create_random_vectors(1, dimension)[0]

    index_types = ["flat", "ivf", "hnsw"]
    results = []

    for idx_type in index_types:
        print(f"\nTesting index type: {idx_type.upper()}")
        print("-" * 40)

        store = FAISSVectorStore(dimension=dimension, index_type=idx_type)

        # Time indexing
        start = time.time()
        store.add(documents, vectors)
        index_time = time.time() - start

        # Time searching (average over queries)
        num_queries = 100
        start = time.time()
        for _ in range(num_queries):
            store.search(query, top_k=10)
        search_time = (time.time() - start) / num_queries

        qps = 1.0 / search_time if search_time > 0 else float('inf')

        print(f"  Index build time: {index_time*1000:.1f} ms")
        print(f"  Search time: {search_time*1000:.3f} ms")
        print(f"  Queries per second: {qps:.1f}")

        results.append({
            "index_type": idx_type,
            "num_documents": n_docs,
            "index_time_ms": index_time * 1000,
            "search_time_ms": search_time * 1000,
            "qps": qps
        })

    # Comparison table
    print()
    print("=" * 60)
    print("COMPARISON: Index Types")
    print("-" * 60)
    print(f"{'Index Type':<12} {'Index Time':<15} {'Search Time':<15} {'QPS':<10}")
    print("-" * 60)

    for r in results:
        print(f"{r['index_type'].upper():<12} {r['index_time_ms']:>10.1f} ms   {r['search_time_ms']:>10.3f} ms   {r['qps']:>8.1f}")

    # Save results
    with open("results/faiss_benchmark.json", "w") as f:
        json.dump(results, f, indent=2)


def show_expected_results():
    """Show expected results when FAISS isn't installed."""
    print("EXPECTED RESULTS (typical performance):")
    print("-" * 60)
    print("""
With 50,000 documents (384-dim vectors):

┌────────────┬─────────────┬─────────────┬─────────────┐
│ Index Type │ Index Time  │ Search Time │ QPS         │
├────────────┼─────────────┼─────────────┼─────────────┤
│ FLAT       │ 50 ms       │ 5.0 ms      │ 200         │
│ IVF        │ 200 ms      │ 0.5 ms      │ 2,000       │
│ HNSW       │ 5000 ms     │ 0.1 ms      │ 10,000      │
└────────────┴─────────────┴─────────────┴─────────────┘

Trade-offs:
- FLAT: Exact results, slow search, no index time
- IVF: 99%+ recall, 10x faster, requires training
- HNSW: 95%+ recall, 50x faster, slow to build

For most RAG applications, IVF or HNSW is the right choice.
""")


def demonstrate_practical_usage():
    """
    Show how FAISS would be used in a real RAG system.
    """
    print()
    print("=" * 60)
    print("PRACTICAL USAGE: FAISS in RAG Systems")
    print("=" * 60)
    print("""
TYPICAL RAG ARCHITECTURE:

┌─────────────────────────────────────────────────────────────┐
│                     INDEXING PHASE                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   Documents → Chunking → Embedding → FAISS Index           │
│                                                             │
│   "Company policy..."  →  [0.23, ...]  →  ┌─────────┐      │
│   "Product manual..."  →  [0.45, ...]  →  │  FAISS  │      │
│   "FAQ answers..."     →  [-0.12, ...] →  │  Index  │      │
│                                           └─────────┘      │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│                     QUERY PHASE                            │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   User Query → Embed → Search FAISS → Get Top K → LLM      │
│                                                             │
│   "What's the          [0.31, ...]   "Return policy is..." │
│    return policy?"  →       ↓       →  + other matches     │
│                        FAISS Search         ↓               │
│                           ↓              Augmented          │
│                        < 1ms!            Prompt → LLM      │
└─────────────────────────────────────────────────────────────┘

CODE PATTERN:

```python
import faiss
from sentence_transformers import SentenceTransformer

# Setup
embedder = SentenceTransformer('all-MiniLM-L6-v2')
dimension = 384
index = faiss.IndexFlatL2(dimension)

# Index documents
docs = ["doc1...", "doc2...", "doc3..."]
vectors = embedder.encode(docs)
index.add(vectors.astype('float32'))

# Search
query = "What is the return policy?"
query_vec = embedder.encode([query]).astype('float32')
distances, indices = index.search(query_vec, k=5)

# Get top documents
top_docs = [docs[i] for i in indices[0]]

# Build prompt for LLM
context = "\\n".join(top_docs)
prompt = f"Context:\\n{context}\\n\\nQuestion: {query}\\nAnswer:"
```

CHOOSING THE RIGHT INDEX:

| Use Case              | Recommended Index | Why                    |
|----------------------|-------------------|------------------------|
| < 10K docs           | Flat              | Exact, fast enough     |
| 10K - 1M docs        | IVF               | Good balance           |
| > 1M docs            | HNSW              | Best search speed      |
| Memory constrained   | IVF + PQ          | Compressed vectors     |
| GPU available        | GPU Flat/IVF      | Massive parallelism    |
""")

    print("\n→ Next: Run rag_minimal.py to see a complete RAG system")


if __name__ == "__main__":
    benchmark_index_types()
    demonstrate_practical_usage()
