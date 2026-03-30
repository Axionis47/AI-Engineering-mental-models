"""
Hierarchical Chunks: Parent-Child Relationships for Precision + Context

WHY THIS EXISTS:
Semantic chunking (see semantic_chunking.py) fixed broken boundaries, but
introduced a new problem: small chunks give precise retrieval but lose
surrounding context. Large chunks preserve context but dilute retrieval.

THE SOLUTION:
Use SMALL chunks for retrieval (precise matching) but return the PARENT
chunk for generation (full context). This gives you the best of both:
- Precise: "self-attention allows the model to weigh importance"
- Contextual: the entire paragraph that sentence lives in

RUN THIS:
    python3 hierarchical_chunks.py

OBSERVE:
- Child chunks are small and precise for matching
- Parent chunks are large and contextual for generation
- When a child matches, its parent provides the LLM with full context
- Answer quality improves significantly over flat chunking
"""

from pathlib import Path
import sys
import re

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import json
import time
import numpy as np


# =============================================================================
# Same corpus for consistent comparison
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


def split_sentences(text: str) -> list:
    """Split text into sentences."""
    sentences = re.split(r'(?<=[.!?])\s+(?=[A-Z])', text)
    return [s.strip() for s in sentences if s.strip()]


def build_hierarchy(text: str, parent_size: int = 600, child_size: int = 150) -> dict:
    """
    Build a two-level chunk hierarchy.

    Level 1 (Parents): Large chunks with full context (~600 chars)
    Level 2 (Children): Small chunks for precise retrieval (~150 chars)

    Each child knows its parent. Search children, return parents.
    """
    sentences = split_sentences(text)

    # Build parent chunks first
    parents = []
    current_sentences = []
    current_length = 0

    for sentence in sentences:
        if current_length + len(sentence) > parent_size and current_sentences:
            parent_text = " ".join(current_sentences)
            parents.append({
                "id": f"parent_{len(parents)}",
                "text": parent_text,
                "char_count": len(parent_text),
                "sentence_count": len(current_sentences),
                "sentences": list(current_sentences),
                "children": [],
            })
            current_sentences = []
            current_length = 0

        current_sentences.append(sentence)
        current_length += len(sentence)

    if current_sentences:
        parent_text = " ".join(current_sentences)
        parents.append({
            "id": f"parent_{len(parents)}",
            "text": parent_text,
            "char_count": len(parent_text),
            "sentence_count": len(current_sentences),
            "sentences": list(current_sentences),
            "children": [],
        })

    # Build children within each parent
    all_children = []
    for parent in parents:
        child_sentences = []
        child_length = 0

        for sentence in parent["sentences"]:
            if child_length + len(sentence) > child_size and child_sentences:
                child_text = " ".join(child_sentences)
                child = {
                    "id": f"{parent['id']}_child_{len(parent['children'])}",
                    "parent_id": parent["id"],
                    "text": child_text,
                    "char_count": len(child_text),
                    "sentence_count": len(child_sentences),
                }
                parent["children"].append(child)
                all_children.append(child)
                child_sentences = []
                child_length = 0

            child_sentences.append(sentence)
            child_length += len(sentence)

        if child_sentences:
            child_text = " ".join(child_sentences)
            child = {
                "id": f"{parent['id']}_child_{len(parent['children'])}",
                "parent_id": parent["id"],
                "text": child_text,
                "char_count": len(child_text),
                "sentence_count": len(child_sentences),
            }
            parent["children"].append(child)
            all_children.append(child)

    return {
        "parents": parents,
        "children": all_children,
        "parent_lookup": {p["id"]: p for p in parents},
    }


def simple_embed(text: str, dim: int = 64) -> np.ndarray:
    """Deterministic embedding for demo purposes."""
    np.random.seed(hash(text.lower().strip()[:100]) % (2**31))
    vec = np.random.randn(dim)
    words = text.lower().split()
    for i, word in enumerate(words[:dim]):
        vec[i % dim] += len(word) * 0.1
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec = vec / norm
    return vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def hierarchical_search(query: str, hierarchy: dict, top_k: int = 3) -> list:
    """
    Search children for precision, return parents for context.

    1. Embed the query
    2. Compare against all CHILD chunks
    3. For each matching child, retrieve its PARENT
    4. Deduplicate parents
    5. Return parent chunks (full context)
    """
    query_vec = simple_embed(query)

    # Score all children
    scored_children = []
    for child in hierarchy["children"]:
        child_vec = simple_embed(child["text"])
        score = cosine_similarity(query_vec, child_vec)
        scored_children.append({**child, "score": score})

    scored_children.sort(key=lambda x: x["score"], reverse=True)

    # Get unique parents from top children
    seen_parents = set()
    parent_results = []

    for child in scored_children:
        parent_id = child["parent_id"]
        if parent_id not in seen_parents:
            seen_parents.add(parent_id)
            parent = hierarchy["parent_lookup"][parent_id]
            parent_results.append({
                "parent_text": parent["text"],
                "parent_id": parent_id,
                "matched_child": child["text"],
                "child_score": child["score"],
                "parent_char_count": parent["char_count"],
                "child_char_count": child["char_count"],
            })

        if len(parent_results) >= top_k:
            break

    return parent_results


def flat_search(query: str, chunks: list, top_k: int = 3) -> list:
    """Simple flat search for comparison."""
    query_vec = simple_embed(query)
    scored = []
    for chunk in chunks:
        chunk_vec = simple_embed(chunk["text"])
        score = cosine_similarity(query_vec, chunk_vec)
        scored.append({**chunk, "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def semantic_chunk_flat(text: str, target_size: int = 300) -> list:
    """Flat semantic chunking for comparison."""
    sentences = split_sentences(text)
    chunks = []
    current = []
    current_len = 0

    for sent in sentences:
        if current_len + len(sent) > target_size and current:
            chunks.append({"text": " ".join(current), "char_count": current_len})
            current = []
            current_len = 0
        current.append(sent)
        current_len += len(sent)

    if current:
        chunks.append({"text": " ".join(current), "char_count": current_len})

    return chunks


def demonstrate_hierarchical_chunks():
    """
    Show how parent-child chunking gives precision AND context.
    """
    print("=" * 60)
    print("HIERARCHICAL CHUNKS: Precision + Context")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Build hierarchies for all documents ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Building the Hierarchy")
    print("=" * 60)

    all_children = []
    all_parents = []
    full_hierarchy = {"parents": [], "children": [], "parent_lookup": {}}

    for doc in DOCUMENTS:
        hierarchy = build_hierarchy(doc["text"], parent_size=600, child_size=150)

        for p in hierarchy["parents"]:
            p["doc_title"] = doc["title"]
            p["doc_id"] = doc["id"]
        for c in hierarchy["children"]:
            c["doc_title"] = doc["title"]
            c["doc_id"] = doc["id"]

        full_hierarchy["parents"].extend(hierarchy["parents"])
        full_hierarchy["children"].extend(hierarchy["children"])
        full_hierarchy["parent_lookup"].update(hierarchy["parent_lookup"])

    print(f"\n  Documents:      {len(DOCUMENTS)}")
    print(f"  Parent chunks:  {len(full_hierarchy['parents'])}")
    print(f"  Child chunks:   {len(full_hierarchy['children'])}")

    avg_parent = np.mean([p["char_count"] for p in full_hierarchy["parents"]])
    avg_child = np.mean([c["char_count"] for c in full_hierarchy["children"]])
    print(f"  Avg parent size: {avg_parent:.0f} chars")
    print(f"  Avg child size:  {avg_child:.0f} chars")

    # Show hierarchy for one document
    doc0_parents = [p for p in full_hierarchy["parents"] if p["doc_id"] == "doc_1"]
    print(f"\n  Hierarchy for '{DOCUMENTS[0]['title']}':")
    for p in doc0_parents:
        children = [c for c in full_hierarchy["children"] if c["parent_id"] == p["id"]]
        print(f"    Parent '{p['id']}' ({p['char_count']} chars):")
        for c in children:
            print(f"      Child '{c['id']}' ({c['char_count']} chars): '{c['text'][:50]}...'")

    results["experiments"].append({
        "name": "hierarchy_structure",
        "total_parents": len(full_hierarchy["parents"]),
        "total_children": len(full_hierarchy["children"]),
        "avg_parent_chars": round(avg_parent),
        "avg_child_chars": round(avg_child),
    })

    # ---- Experiment 2: Hierarchical vs flat search ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Hierarchical vs Flat Search")
    print("=" * 60)

    # Build flat chunks for comparison
    flat_chunks = []
    for doc in DOCUMENTS:
        chunks = semantic_chunk_flat(doc["text"], target_size=300)
        for c in chunks:
            c["doc_title"] = doc["title"]
            c["doc_id"] = doc["id"]
        flat_chunks.extend(chunks)

    test_queries = [
        "How does self-attention work?",
        "What are the benefits of using RAG?",
        "What is HNSW and how does it work?",
    ]

    for query in test_queries:
        print(f"\n  Query: '{query}'")

        # Flat search
        flat_results = flat_search(query, flat_chunks, top_k=1)
        flat_top = flat_results[0]

        # Hierarchical search
        hier_results = hierarchical_search(query, full_hierarchy, top_k=1)
        hier_top = hier_results[0]

        print(f"\n    FLAT result ({flat_top['char_count']} chars, score: {flat_top['score']:.3f}):")
        print(f"      '{flat_top['text'][:80]}...'")

        print(f"\n    HIERARCHICAL result:")
        print(f"      Matched child ({hier_top['child_char_count']} chars, "
              f"score: {hier_top['child_score']:.3f}):")
        print(f"        '{hier_top['matched_child'][:80]}...'")
        print(f"      Returned parent ({hier_top['parent_char_count']} chars):")
        print(f"        '{hier_top['parent_text'][:80]}...'")

        print(f"\n    KEY INSIGHT: Child gave precise match, parent gave full context!")

        results["experiments"].append({
            "name": "search_comparison",
            "query": query,
            "flat": {
                "chars": flat_top["char_count"],
                "score": round(flat_top["score"], 4),
            },
            "hierarchical": {
                "child_chars": hier_top["child_char_count"],
                "parent_chars": hier_top["parent_char_count"],
                "child_score": round(hier_top["child_score"], 4),
            },
        })

    # ---- Experiment 3: LLM answer quality ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: LLM Answer Quality -- Flat vs Hierarchical")
    print("=" * 60)

    query = "Explain how vector databases enable efficient similarity search and what algorithms they use."

    # Flat search
    flat_results = flat_search(query, flat_chunks, top_k=2)
    flat_context = "\n---\n".join(r["text"] for r in flat_results)

    # Hierarchical search
    hier_results = hierarchical_search(query, full_hierarchy, top_k=2)
    hier_context = "\n---\n".join(r["parent_text"] for r in hier_results)

    system_prompt = (
        "Answer the question based ONLY on the provided context. "
        "Be specific and cite details from the context."
    )

    print(f"\n  Query: '{query}'")
    print(f"\n  Flat context: {len(flat_context)} chars from {len(flat_results)} chunks")
    print(f"  Hierarchical context: {len(hier_context)} chars from {len(hier_results)} parent chunks")

    flat_response = client.messages.create(
        model="llama3.2",
        max_tokens=400,
        messages=[{"role": "user", "content": query}],
        system=f"{system_prompt}\n\nContext:\n{flat_context}"
    )
    flat_answer = flat_response.content[0].text

    hier_response = client.messages.create(
        model="llama3.2",
        max_tokens=400,
        messages=[{"role": "user", "content": query}],
        system=f"{system_prompt}\n\nContext:\n{hier_context}"
    )
    hier_answer = hier_response.content[0].text

    print(f"\n  FLAT answer ({len(flat_answer)} chars):")
    print(f"    {flat_answer[:300]}")

    print(f"\n  HIERARCHICAL answer ({len(hier_answer)} chars):")
    print(f"    {hier_answer[:300]}")

    results["experiments"].append({
        "name": "answer_quality",
        "query": query,
        "flat_context_chars": len(flat_context),
        "hierarchical_context_chars": len(hier_context),
        "flat_answer": flat_answer,
        "hierarchical_answer": hier_answer,
    })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: The Hierarchical Advantage")
    print("=" * 60)
    print(f"""
THE CHUNKING PROGRESSION:

  1. NAIVE (fixed-size):
     - Breaks mid-sentence
     - Destroys meaning
     - Poor retrieval AND generation

  2. SEMANTIC (sentence-boundary):
     - Clean boundaries
     - Complete thoughts
     - Better retrieval, better generation

  3. HIERARCHICAL (parent-child):
     - Small children: precise retrieval matching
     - Large parents: rich context for generation
     - Best of both worlds

HOW IT WORKS:
  Query --> Embed --> Search CHILDREN (small, precise)
                      |
                      v
                 Find matching child
                      |
                      v
                 Return its PARENT (large, contextual)
                      |
                      v
                 LLM generates with full context

WHY THIS MATTERS:
  - Avg child chunk: {avg_child:.0f} chars (focused for retrieval)
  - Avg parent chunk: {avg_parent:.0f} chars (rich for generation)
  - The child "finds" the right spot; the parent "explains" the full picture

PRODUCTION INSIGHT:
  Real systems often use 3 levels:
  - Document level (broadest context)
  - Section level (paragraph context)
  - Sentence level (precise retrieval)

--> This completes Module 1. Continue to ../02-query-engineering/
""")

    results["summary"] = {
        "strategy": "hierarchical_parent_child",
        "levels": {
            "children": {"purpose": "precise retrieval", "avg_chars": round(avg_child)},
            "parents": {"purpose": "contextual generation", "avg_chars": round(avg_parent)},
        },
        "advantages": [
            "Precise matching through small child chunks",
            "Rich context through large parent chunks",
            "No tradeoff between precision and context",
            "Clean sentence boundaries at all levels",
        ],
        "chunking_progression": [
            "naive (broken) --> semantic (clean) --> hierarchical (precise + contextual)",
        ],
    }

    # Save results
    results_path = Path(__file__).parent / "results" / "hierarchical_chunks_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_hierarchical_chunks()
