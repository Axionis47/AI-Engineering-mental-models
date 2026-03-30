"""
Naive Vector Search: Why We Need Better Solutions

WHY THIS EXISTS:
The simplest approach to vector search: compare query against ALL vectors.
This works, but doesn't scale. Understanding why leads to better solutions.

THE PROBLEM:
- 1 million documents = 1 million comparisons per query
- O(n) complexity = slow at scale
- No way around it with brute force

RUN THIS:
    python3 naive_search.py

OBSERVE:
- Search time grows linearly with data size
- Works fine for small datasets
- Breaks down at scale (thousands+ documents)
"""

import numpy as np
import time
from typing import List, Tuple, Dict
import json


class NaiveVectorStore:
    """
    Brute-force vector search.

    Simple and correct, but O(n) per query.
    """

    def __init__(self, dimension: int = 384):
        self.dimension = dimension
        self.vectors: List[np.ndarray] = []
        self.documents: List[str] = []
        self.metadata: List[Dict] = []

    def add(self, document: str, vector: np.ndarray, metadata: Dict = None):
        """Add a document and its vector."""
        self.documents.append(document)
        self.vectors.append(vector)
        self.metadata.append(metadata or {})

    def add_batch(self, documents: List[str], vectors: np.ndarray, metadata: List[Dict] = None):
        """Add multiple documents at once."""
        for i, (doc, vec) in enumerate(zip(documents, vectors)):
            meta = metadata[i] if metadata else {}
            self.add(doc, vec, meta)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> List[Tuple[str, float, Dict]]:
        """
        Search for most similar documents.

        Returns: List of (document, similarity_score, metadata)
        """
        if len(self.vectors) == 0:
            return []

        # Calculate similarity to ALL vectors (the expensive part)
        similarities = []
        for i, vec in enumerate(self.vectors):
            sim = self._cosine_similarity(query_vector, vec)
            similarities.append((self.documents[i], sim, self.metadata[i]))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def _cosine_similarity(self, v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity."""
        dot = np.dot(v1, v2)
        norm = np.linalg.norm(v1) * np.linalg.norm(v2)
        return float(dot / (norm + 1e-8))

    def __len__(self):
        return len(self.vectors)


def create_random_vectors(n: int, dim: int = 384) -> np.ndarray:
    """Create random normalized vectors for testing."""
    vectors = np.random.randn(n, dim)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / norms


def demonstrate_naive_search():
    """
    Show the scalability problem with naive search.
    """
    print("=" * 60)
    print("NAIVE VECTOR SEARCH: The Scalability Problem")
    print("=" * 60)
    print()

    dimension = 384

    # Test different data sizes
    sizes = [100, 500, 1000, 5000, 10000]

    results = []

    print("BENCHMARK: Search Time vs Data Size")
    print("-" * 50)
    print(f"{'Documents':<12} {'Add Time':<12} {'Search Time':<12} {'Searches/sec':<12}")
    print("-" * 50)

    for n in sizes:
        store = NaiveVectorStore(dimension=dimension)

        # Create test data
        documents = [f"Document number {i} about topic {i % 10}" for i in range(n)]
        vectors = create_random_vectors(n, dimension)

        # Time adding documents
        start = time.time()
        store.add_batch(documents, vectors)
        add_time = time.time() - start

        # Time searching (average over multiple queries)
        query = create_random_vectors(1, dimension)[0]
        num_queries = 100

        start = time.time()
        for _ in range(num_queries):
            store.search(query, top_k=5)
        search_time = (time.time() - start) / num_queries

        searches_per_sec = 1.0 / search_time if search_time > 0 else float('inf')

        print(f"{n:<12} {add_time*1000:>8.2f} ms  {search_time*1000:>8.2f} ms  {searches_per_sec:>10.1f}")

        results.append({
            "num_documents": n,
            "add_time_ms": add_time * 1000,
            "search_time_ms": search_time * 1000,
            "searches_per_second": searches_per_sec
        })

    # Extrapolation
    print()
    print("=" * 60)
    print("EXTRAPOLATION: What Happens at Scale?")
    print("-" * 50)

    # Linear extrapolation based on largest test
    base_time = results[-1]["search_time_ms"]
    base_size = results[-1]["num_documents"]

    print(f"Based on {base_size} docs taking {base_time:.2f}ms per search:")
    print()

    extrapolations = [
        (100_000, "100K docs (small knowledge base)"),
        (1_000_000, "1M docs (medium knowledge base)"),
        (10_000_000, "10M docs (large knowledge base)"),
        (100_000_000, "100M docs (web-scale)"),
    ]

    for size, description in extrapolations:
        estimated_time = (size / base_size) * base_time
        estimated_qps = 1000 / estimated_time if estimated_time > 0 else 0

        if estimated_time < 1000:
            time_str = f"{estimated_time:.1f} ms"
        elif estimated_time < 60000:
            time_str = f"{estimated_time/1000:.1f} sec"
        else:
            time_str = f"{estimated_time/60000:.1f} min"

        print(f"{description}")
        print(f"  → {time_str} per query, {estimated_qps:.2f} QPS")
        print()

    # The problem
    print("=" * 60)
    print("THE PROBLEM")
    print("-" * 50)
    print("""
NAIVE SEARCH IS O(n):
- Every query compares against ALL documents
- No way to avoid checking every vector
- Perfectly accurate, but doesn't scale

FOR REAL APPLICATIONS:
- Chatbots need < 100ms response time
- RAG systems query on every user message
- 1M docs × 1000 users = impossible with naive search

THE SOLUTION: Approximate Nearest Neighbor (ANN)
- Trade tiny accuracy loss for massive speedup
- Index structure enables sub-linear search
- FAISS, Annoy, ScaNN, HNSW, etc.

Common ANN approaches:
1. FAISS (Facebook): Product quantization, IVF indexes
2. Annoy (Spotify): Random projection trees
3. HNSW: Hierarchical navigable small world graphs
4. ScaNN (Google): Learned quantization

→ Next: Run faiss_intro.py to see how FAISS solves this
""")

    # Save results
    with open("results/naive_search_benchmark.json", "w") as f:
        json.dump({
            "dimension": dimension,
            "benchmarks": results,
            "conclusion": "O(n) complexity makes naive search impractical at scale"
        }, f, indent=2)

    print("\nResults saved to results/naive_search_benchmark.json")


if __name__ == "__main__":
    demonstrate_naive_search()
