"""
Sentence Embeddings: From Words to Documents

WHY THIS EXISTS:
Word2Vec embeds words. But for memory systems, we need to embed
entire sentences, paragraphs, or documents.

THE EVOLUTION:
- Word2Vec: One vector per word
- Sentence Transformers: One vector per sentence/document
- Same principle: Similar meaning → Similar vectors

RUN THIS:
    python3 sentence_embeddings.py

REQUIREMENTS:
    pip install sentence-transformers

OBSERVE:
- Entire sentences become single vectors
- Semantic similarity works at document level
- This is the foundation of RAG systems
"""

import numpy as np
from typing import List, Tuple, Dict
import json

# Try to import sentence-transformers, fall back to simulation if not available
try:
    from sentence_transformers import SentenceTransformer
    HAVE_SENTENCE_TRANSFORMERS = True
except ImportError:
    HAVE_SENTENCE_TRANSFORMERS = False
    print("Note: sentence-transformers not installed. Using simulated embeddings.")
    print("Install with: pip install sentence-transformers")
    print()


class SentenceEmbedder:
    """
    Embed sentences/documents into vectors.

    Uses sentence-transformers if available, otherwise simulates
    the behavior for demonstration purposes.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.dim = 384  # Dimension of all-MiniLM-L6-v2

        if HAVE_SENTENCE_TRANSFORMERS:
            print(f"Loading model: {model_name}")
            self.model = SentenceTransformer(model_name)
            self.dim = self.model.get_sentence_embedding_dimension()
            print(f"Embedding dimension: {self.dim}")
        else:
            self.model = None
            self._setup_simulation()

    def _setup_simulation(self):
        """Set up simulated embeddings for demo without dependencies."""
        # Create word vectors that will be averaged for sentences
        np.random.seed(42)
        self.word_vectors: Dict[str, np.ndarray] = {}

        # Topic clusters
        topics = {
            "tech": ["python", "programming", "code", "software", "developer", "api", "database", "algorithm"],
            "pets": ["dog", "cat", "pet", "animal", "puppy", "kitten", "fur", "bark", "meow"],
            "food": ["eat", "food", "restaurant", "cook", "recipe", "delicious", "taste", "meal"],
            "travel": ["travel", "vacation", "trip", "flight", "hotel", "destination", "tourist", "visit"],
            "work": ["work", "job", "office", "meeting", "project", "deadline", "colleague", "task"],
        }

        for topic_name, words in topics.items():
            # Create a topic vector
            topic_vec = np.random.randn(self.dim)
            topic_vec = topic_vec / np.linalg.norm(topic_vec)

            for word in words:
                # Words in same topic cluster together
                noise = np.random.randn(self.dim) * 0.3
                self.word_vectors[word.lower()] = topic_vec + noise

        # Common words (low signal)
        for word in ["the", "a", "is", "are", "to", "of", "and", "in", "that", "it", "for", "with"]:
            self.word_vectors[word] = np.random.randn(self.dim) * 0.1

    def embed(self, text: str) -> np.ndarray:
        """Embed a single text."""
        if self.model:
            return self.model.encode(text)
        else:
            return self._simulate_embed(text)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Embed multiple texts efficiently."""
        if self.model:
            return self.model.encode(texts)
        else:
            return np.array([self._simulate_embed(t) for t in texts])

    def _simulate_embed(self, text: str) -> np.ndarray:
        """Simulate sentence embedding by averaging word vectors."""
        words = text.lower().split()
        vectors = []

        for word in words:
            # Clean punctuation
            word = ''.join(c for c in word if c.isalnum())
            if word in self.word_vectors:
                vectors.append(self.word_vectors[word])

        if vectors:
            avg = np.mean(vectors, axis=0)
            # Normalize
            return avg / (np.linalg.norm(avg) + 1e-8)
        else:
            return np.random.randn(self.dim) * 0.1

    @staticmethod
    def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
        """Compute cosine similarity."""
        return float(np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8))


def demonstrate_sentence_embeddings():
    """
    Show how sentence embeddings work for semantic search.
    """
    print("=" * 60)
    print("SENTENCE EMBEDDINGS: Meaning as Vectors")
    print("=" * 60)
    print()

    embedder = SentenceEmbedder()

    # Test documents - grouped by topic
    documents = [
        # Tech cluster
        "Python is a great programming language for beginners",
        "Learning to code opens many career opportunities",
        "Software developers use various programming languages",

        # Pet cluster
        "My dog loves to play fetch in the park",
        "Cats are independent but affectionate pets",
        "Taking care of a puppy requires patience and time",

        # Food cluster
        "The restaurant serves delicious Italian food",
        "Cooking at home is healthier than eating out",
        "I love trying new recipes on weekends",

        # Travel cluster
        "Planning a vacation to Europe next summer",
        "The flight to Paris takes about 8 hours",
        "Hotels near tourist attractions are expensive",
    ]

    print("STEP 1: Embedding Documents")
    print("-" * 40)
    print(f"Embedding {len(documents)} documents...")

    embeddings = embedder.embed_batch(documents)
    print(f"Embedding shape: {embeddings.shape}")
    print(f"Each document → {embeddings.shape[1]}-dimensional vector")
    print()

    # Test queries
    print("STEP 2: Semantic Search Demo")
    print("-" * 40)
    print()

    queries = [
        "How do I learn Python?",
        "Tell me about pets",
        "Where should I eat dinner?",
        "I want to go on a trip",
    ]

    for query in queries:
        print(f"Query: '{query}'")
        query_embedding = embedder.embed(query)

        # Calculate similarities
        similarities = [
            (doc, embedder.cosine_similarity(query_embedding, emb))
            for doc, emb in zip(documents, embeddings)
        ]

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        print("Top 3 matches:")
        for doc, score in similarities[:3]:
            print(f"  [{score:.3f}] {doc[:50]}...")
        print()

    # Show clustering
    print("=" * 60)
    print("STEP 3: Document Clustering")
    print("-" * 40)
    print()

    # Calculate similarity matrix
    print("Similarity matrix (documents grouped by topic):")
    print()
    print("     ", end="")
    for i in range(len(documents)):
        print(f"D{i:02d} ", end="")
    print()

    for i, (doc_i, emb_i) in enumerate(zip(documents, embeddings)):
        print(f"D{i:02d}: ", end="")
        for j, (doc_j, emb_j) in enumerate(zip(documents, embeddings)):
            sim = embedder.cosine_similarity(emb_i, emb_j)
            if sim > 0.7:
                marker = "███"
            elif sim > 0.5:
                marker = "▓▓▓"
            elif sim > 0.3:
                marker = "░░░"
            else:
                marker = "   "
            print(f"{marker} ", end="")
        print(f" | {doc_i[:30]}...")

    print()
    print("Legend: ███ = high similarity, ▓▓▓ = medium, ░░░ = low")

    # Why this matters
    print()
    print("=" * 60)
    print("WHY THIS MATTERS FOR AGENTS")
    print("=" * 60)
    print("""
SEMANTIC MEMORY RETRIEVAL:
- Store all facts/documents as embeddings
- When user asks a question, embed the query
- Find most similar stored items
- Include them in context for the LLM

Example Memory System:

┌────────────────────────────────────────────────────────────┐
│ Stored Memories (as embeddings):                           │
│                                                            │
│ [0.23, -0.11, ...] → "User prefers Python over JavaScript" │
│ [0.45, 0.32, ...]  → "User has a dog named Max"            │
│ [0.12, -0.08, ...] → "User's birthday is March 15"         │
│ [-0.31, 0.22, ...] → "User works as a data scientist"      │
└────────────────────────────────────────────────────────────┘

Query: "What programming language should I recommend?"
→ Embed query
→ Highest similarity: "User prefers Python over JavaScript"
→ Include in context: "Note: User prefers Python"
→ LLM responds with Python recommendation!

This is the foundation of RAG (Retrieval-Augmented Generation).

→ Next: Module 3 shows how to build the retrieval system
""")

    # Save results
    results = {
        "model": embedder.model_name,
        "embedding_dim": embedder.dim,
        "num_documents": len(documents),
        "sample_queries": queries,
        "documents": documents
    }

    with open("results/sentence_embeddings_demo.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/sentence_embeddings_demo.json")


if __name__ == "__main__":
    demonstrate_sentence_embeddings()
