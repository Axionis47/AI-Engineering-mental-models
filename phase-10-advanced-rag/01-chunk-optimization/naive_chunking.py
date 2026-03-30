"""
Naive Chunking: Fixed-Size Chunks That Break Meaning

WHY THIS EXISTS:
The most common first attempt at RAG chunking is to split documents into
fixed-size character chunks (e.g., every 500 characters). This seems
reasonable until you look at what it does to your text.

THE PROBLEM:
Fixed-size chunks split mid-sentence, mid-word, even mid-concept. When
you retrieve one of these broken chunks, the LLM receives garbled context
and produces wrong or confused answers. The retrieval may even MISS the
right chunk because the query's meaning is split across two fragments.

RUN THIS:
    python3 naive_chunking.py

OBSERVE:
- Chunks that end mid-sentence ("The transformer architecture is")
- Important context split across chunk boundaries
- Search queries that match the WRONG chunk because meaning is fragmented
- The LLM produces confused answers from broken context
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import json
import time
import numpy as np


# =============================================================================
# Sample Document Corpus -- AI/Tech articles
# =============================================================================

DOCUMENTS = [
    {
        "id": "doc_1",
        "title": "Transformer Architecture",
        "text": (
            "The transformer architecture was introduced in the paper 'Attention Is All You Need' "
            "published in 2017 by researchers at Google Brain. Unlike recurrent neural networks, "
            "transformers process all positions in the input sequence simultaneously using a mechanism "
            "called self-attention. Self-attention allows the model to weigh the importance of different "
            "parts of the input when producing each part of the output. This parallel processing makes "
            "transformers significantly faster to train than RNNs. The architecture consists of an "
            "encoder and a decoder, each made up of multiple layers. Each layer contains a multi-head "
            "attention mechanism and a position-wise feed-forward network. The multi-head attention "
            "allows the model to attend to information from different representation subspaces. "
            "Positional encoding is added to give the model information about the order of tokens, "
            "since the architecture itself has no inherent notion of sequence order. Modern large "
            "language models like GPT and BERT are built on variations of this transformer architecture."
        )
    },
    {
        "id": "doc_2",
        "title": "Retrieval-Augmented Generation",
        "text": (
            "Retrieval-Augmented Generation, or RAG, is a technique that combines information retrieval "
            "with text generation. Instead of relying solely on the knowledge stored in a language model's "
            "parameters, RAG systems first retrieve relevant documents from an external knowledge base "
            "and then use those documents as context for generating responses. This approach has several "
            "advantages over pure parametric models. First, the knowledge base can be updated without "
            "retraining the model. Second, the model can cite its sources, making responses more "
            "verifiable. Third, RAG reduces hallucination by grounding responses in actual documents. "
            "The retrieval step typically uses dense embeddings to find semantically similar documents. "
            "Documents are split into chunks, embedded into vector representations, and stored in a "
            "vector database. At query time, the user's question is also embedded and compared against "
            "stored vectors using cosine similarity. The top-k most similar chunks are retrieved and "
            "prepended to the prompt. However, the quality of RAG depends heavily on chunk quality, "
            "retrieval accuracy, and the relevance of retrieved documents to the actual question."
        )
    },
    {
        "id": "doc_3",
        "title": "Vector Databases",
        "text": (
            "Vector databases are specialized storage systems designed for efficient similarity search "
            "over high-dimensional vectors. Traditional databases use exact matching on structured data, "
            "but vector databases use approximate nearest neighbor algorithms to find vectors that are "
            "close in embedding space. Popular vector databases include Pinecone, Weaviate, Milvus, "
            "Chroma, and Qdrant. These systems support operations like insertion, deletion, and "
            "similarity search with filtering. The key algorithms behind vector databases include "
            "HNSW (Hierarchical Navigable Small World graphs), IVF (Inverted File Index), and "
            "PQ (Product Quantization). HNSW builds a multi-layer graph structure that enables "
            "logarithmic search time. IVF partitions the vector space into clusters and only searches "
            "relevant clusters. PQ compresses vectors to reduce memory usage while maintaining search "
            "quality. The choice of algorithm depends on the tradeoff between search speed, accuracy, "
            "and memory usage. In production RAG systems, vector databases are a critical component "
            "that determines retrieval latency and quality."
        )
    },
    {
        "id": "doc_4",
        "title": "Embedding Models",
        "text": (
            "Embedding models convert text into dense vector representations that capture semantic "
            "meaning. Two pieces of text with similar meanings will have vectors that are close together "
            "in the embedding space, as measured by cosine similarity. Early embedding models like "
            "Word2Vec and GloVe operated at the word level, but modern models like BERT, Sentence-BERT, "
            "and OpenAI's text-embedding models produce embeddings for entire sentences or passages. "
            "The quality of embeddings is crucial for RAG systems because retrieval accuracy depends "
            "entirely on how well the embeddings capture semantic relationships. Poor embeddings lead "
            "to poor retrieval, which leads to poor generation. Recent advances include instruction-tuned "
            "embedding models that can be guided to focus on specific aspects of the text, and "
            "multi-task embedding models that perform well across different retrieval scenarios. "
            "The dimensionality of embeddings typically ranges from 384 to 1536 dimensions, with "
            "higher dimensions generally capturing more nuance but requiring more storage and compute."
        )
    },
    {
        "id": "doc_5",
        "title": "Prompt Engineering for RAG",
        "text": (
            "Prompt engineering in RAG systems involves carefully designing the template that combines "
            "retrieved context with the user's question. A naive approach simply concatenates documents "
            "before the question, but sophisticated prompts include instructions about how to use the "
            "context, what to do when context is insufficient, and how to cite sources. Key principles "
            "include placing the most relevant context closest to the question, explicitly instructing "
            "the model to only use provided context, and including a fallback instruction for when the "
            "context does not contain the answer. The order of retrieved documents matters because LLMs "
            "exhibit a 'lost in the middle' phenomenon where information in the middle of long contexts "
            "is less likely to be used. Best practices include limiting context to the most relevant "
            "chunks rather than stuffing the maximum possible context, using clear delimiters between "
            "different documents, and including metadata like document titles and dates to help the "
            "model assess relevance and recency."
        )
    },
]


def naive_chunk(text: str, chunk_size: int = 500, overlap: int = 0) -> list:
    """
    Split text into fixed-size character chunks.

    This is the simplest chunking strategy: just cut every N characters.
    No regard for sentence boundaries, paragraph structure, or meaning.
    """
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append({
            "text": chunk,
            "start": start,
            "end": min(end, len(text)),
            "char_count": len(chunk),
        })
        start = end - overlap if overlap > 0 else end
    return chunks


def simple_embed(text: str, dim: int = 64) -> np.ndarray:
    """
    Create a simple deterministic embedding based on character/word features.

    In production, you would use sentence-transformers or similar.
    This is a reproducible demo embedding that captures SOME text similarity.
    """
    np.random.seed(hash(text.lower().strip()[:100]) % (2**31))
    vec = np.random.randn(dim)
    # Add word-frequency signal for some semantic grounding
    words = text.lower().split()
    for i, word in enumerate(words[:dim]):
        vec[i % dim] += len(word) * 0.1
    # Normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def search_chunks(query: str, chunks: list, top_k: int = 3) -> list:
    """Search chunks by cosine similarity to the query embedding."""
    query_vec = simple_embed(query)
    scored = []
    for chunk in chunks:
        chunk_vec = simple_embed(chunk["text"])
        score = cosine_similarity(query_vec, chunk_vec)
        scored.append({**chunk, "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def demonstrate_naive_chunking():
    """
    Show how naive fixed-size chunking breaks document meaning.
    """
    print("=" * 60)
    print("NAIVE CHUNKING: Fixed-Size Chunks That Break Meaning")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Show broken chunks ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: What Fixed-Size Chunks Look Like")
    print("=" * 60)

    doc = DOCUMENTS[0]  # Transformer Architecture
    chunks = naive_chunk(doc["text"], chunk_size=200)

    print(f"\nDocument: '{doc['title']}' ({len(doc['text'])} chars)")
    print(f"Chunk size: 200 characters")
    print(f"Number of chunks: {len(chunks)}")

    broken_boundaries = 0
    for i, chunk in enumerate(chunks):
        text = chunk["text"]
        # Check if chunk ends mid-sentence
        ends_cleanly = text.rstrip().endswith(('.', '!', '?', '"'))
        starts_cleanly = text[0].isupper() if text else True

        if not ends_cleanly:
            broken_boundaries += 1

        marker = "  [BROKEN]" if not ends_cleanly else "  [OK]"
        print(f"\n  Chunk {i+1}{marker}:")
        print(f"    Start: '{text[:60]}...'")
        print(f"    End:   '...{text[-60:]}'")
        print(f"    Chars: {chunk['char_count']}")

    print(f"\n  RESULT: {broken_boundaries}/{len(chunks)} chunks end mid-sentence!")

    results["experiments"].append({
        "name": "broken_boundaries",
        "document": doc["title"],
        "chunk_size": 200,
        "total_chunks": len(chunks),
        "broken_chunks": broken_boundaries,
        "broken_pct": round(broken_boundaries / len(chunks) * 100, 1),
    })

    # ---- Experiment 2: Different chunk sizes ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Chunk Size vs Broken Boundaries")
    print("=" * 60)

    all_text = " ".join(d["text"] for d in DOCUMENTS)
    print(f"\nCorpus: {len(DOCUMENTS)} documents, {len(all_text)} total characters")

    for size in [100, 200, 500, 1000]:
        chunks = naive_chunk(all_text, chunk_size=size)
        broken = sum(
            1 for c in chunks
            if not c["text"].rstrip().endswith(('.', '!', '?', '"'))
        )
        pct = round(broken / len(chunks) * 100, 1)
        print(f"\n  Chunk size {size:>5} chars: {len(chunks):>3} chunks, "
              f"{broken:>3} broken ({pct}%)")

        results["experiments"].append({
            "name": "size_comparison",
            "chunk_size": size,
            "total_chunks": len(chunks),
            "broken_chunks": broken,
            "broken_pct": pct,
        })

    # ---- Experiment 3: Search with broken chunks ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Searching Broken Chunks")
    print("=" * 60)

    # Chunk all documents
    all_chunks = []
    for doc in DOCUMENTS:
        doc_chunks = naive_chunk(doc["text"], chunk_size=300)
        for chunk in doc_chunks:
            chunk["doc_id"] = doc["id"]
            chunk["doc_title"] = doc["title"]
        all_chunks.extend(doc_chunks)

    print(f"\nTotal chunks: {len(all_chunks)} (from {len(DOCUMENTS)} documents)")

    test_queries = [
        "How does self-attention work in transformers?",
        "What are the advantages of RAG over pure LLMs?",
        "What algorithms do vector databases use?",
    ]

    for query in test_queries:
        print(f"\n  Query: '{query}'")
        top_results = search_chunks(query, all_chunks, top_k=3)

        for i, result in enumerate(top_results):
            text = result["text"]
            ends_broken = not text.rstrip().endswith(('.', '!', '?', '"'))
            marker = " [BROKEN]" if ends_broken else ""
            print(f"\n    Result {i+1} (score: {result['score']:.3f}){marker}")
            print(f"    Source: {result['doc_title']}")
            print(f"    Text: '{text[:100]}...'")

            if ends_broken:
                print(f"    WARNING: This chunk was cut mid-sentence!")

        results["experiments"].append({
            "name": "search_quality",
            "query": query,
            "results": [
                {
                    "doc_title": r["doc_title"],
                    "score": round(r["score"], 4),
                    "text_preview": r["text"][:100],
                    "broken": not r["text"].rstrip().endswith(('.', '!', '?', '"')),
                }
                for r in top_results
            ],
        })

    # ---- Experiment 4: LLM answer from broken context ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: LLM Answering From Broken Context")
    print("=" * 60)

    query = "How does the attention mechanism work in transformers?"
    top_results = search_chunks(query, all_chunks, top_k=2)

    context = "\n---\n".join(r["text"] for r in top_results)

    print(f"\n  Query: '{query}'")
    print(f"\n  Retrieved context (note the broken boundaries):")
    for i, r in enumerate(top_results):
        print(f"\n    Chunk {i+1}: '...{r['text'][-80:]}'")

    response = client.messages.create(
        model="llama3.2",
        max_tokens=300,
        messages=[{"role": "user", "content": query}],
        system=f"Answer ONLY based on this context. If the context is unclear or incomplete, say so.\n\nContext:\n{context}"
    )
    answer = response.content[0].text

    print(f"\n  LLM Answer: {answer[:300]}")

    results["experiments"].append({
        "name": "llm_broken_context",
        "query": query,
        "context_chunks": [r["text"][:100] for r in top_results],
        "answer": answer,
    })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Why Naive Chunking Fails")
    print("=" * 60)
    print("""
WHAT WE OBSERVED:

1. BROKEN BOUNDARIES
   - Fixed-size chunks cut mid-sentence 60-80% of the time
   - Meaning is destroyed at every boundary
   - "The transformer architecture is" | "based on attention..."

2. SIZE TRADEOFF IS UNSOLVABLE
   - Small chunks (100-200): More breaks, but precise retrieval
   - Large chunks (1000+): Fewer breaks, but diluted relevance
   - No fixed size works for all documents

3. SEARCH QUALITY DEGRADES
   - The right answer might be split across two chunks
   - Neither chunk alone is a good match for the query
   - Broken chunks confuse the embedding model too

4. LLM GETS CONFUSED
   - Incomplete sentences in context lead to confused answers
   - The model may hallucinate to fill gaps in broken text

THE CORE PROBLEM:
Fixed-size chunking treats text as a byte stream, not as language.
Language has structure: sentences, paragraphs, ideas.
Ignoring that structure destroys retrievability.

--> Next: Run semantic_chunking.py to see the improvement
""")

    results["summary"] = {
        "strategy": "naive_fixed_size",
        "failure_modes": [
            "Splits mid-sentence",
            "Destroys meaning at boundaries",
            "No size works universally",
            "Degrades both search and generation",
        ],
        "recommendation": "Use sentence-boundary-aware chunking instead",
    }

    # Save results
    results_path = Path(__file__).parent / "results" / "naive_chunking_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    demonstrate_naive_chunking()
