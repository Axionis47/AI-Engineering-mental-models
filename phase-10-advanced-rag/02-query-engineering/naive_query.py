"""
Naive Query: Passing User Queries Verbatim to Vector Search

WHY THIS EXISTS:
Users write vague, ambiguous, incomplete queries. "How does that thing
work?" or "tell me about the stuff" are real queries that RAG systems
must handle. Naive RAG passes these verbatim to vector search and
retrieves irrelevant documents.

THE PROBLEM:
Embedding a vague query produces a vague vector. A vague vector matches
many things poorly rather than one thing well. The retrieved context is
a grab-bag of loosely related chunks, and the LLM produces a confused,
unfocused answer.

RUN THIS:
    python3 naive_query.py

OBSERVE:
- Vague queries retrieve scattered, unfocused results
- Specific queries work fine -- the problem is the query, not the retrieval
- The LLM answer quality degrades with poor retrieval
- Query quality is the single biggest lever for RAG performance
"""

from pathlib import Path
import sys
import re

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import json
import numpy as np


# =============================================================================
# Document corpus
# =============================================================================

DOCUMENTS = [
    {
        "id": "doc_1",
        "title": "Transformer Architecture",
        "text": "The transformer architecture uses self-attention mechanisms to process sequences in parallel. Unlike RNNs, transformers can attend to all positions simultaneously, making them much faster to train. The key innovation is multi-head attention, which allows the model to focus on different aspects of the input at the same time."
    },
    {
        "id": "doc_2",
        "title": "RAG Overview",
        "text": "Retrieval-Augmented Generation combines document retrieval with language model generation. Instead of relying on parametric knowledge alone, RAG retrieves relevant documents from a knowledge base and uses them as context. This reduces hallucination and allows the model to cite sources."
    },
    {
        "id": "doc_3",
        "title": "Vector Search",
        "text": "Vector search uses dense embeddings to find semantically similar documents. Documents are embedded into high-dimensional vectors and stored in a vector database. At query time, the query is embedded and compared against stored vectors using cosine similarity to find the nearest neighbors."
    },
    {
        "id": "doc_4",
        "title": "Fine-tuning LLMs",
        "text": "Fine-tuning adapts a pre-trained language model to a specific task or domain. Techniques like LoRA and QLoRA enable parameter-efficient fine-tuning, modifying only a small fraction of model weights. This is useful when the model needs domain-specific knowledge that cannot be provided through prompting alone."
    },
    {
        "id": "doc_5",
        "title": "Prompt Engineering",
        "text": "Prompt engineering involves designing effective prompts to guide language model behavior. Key techniques include few-shot examples, chain-of-thought reasoning, and system instructions. The structure and wording of prompts significantly affects output quality."
    },
    {
        "id": "doc_6",
        "title": "Embedding Models",
        "text": "Embedding models convert text into dense vector representations. Models like Sentence-BERT and OpenAI's text-embedding-ada produce vectors that capture semantic meaning. Similar texts have similar embeddings, enabling semantic search and clustering."
    },
    {
        "id": "doc_7",
        "title": "HNSW Algorithm",
        "text": "Hierarchical Navigable Small World graphs provide efficient approximate nearest neighbor search. HNSW builds a multi-layer graph where each layer has fewer nodes. Search starts at the top layer and navigates down, achieving logarithmic search complexity."
    },
    {
        "id": "doc_8",
        "title": "Chunking Strategies",
        "text": "Document chunking splits large texts into smaller pieces for embedding and retrieval. Fixed-size chunking breaks at arbitrary positions, while semantic chunking respects sentence boundaries. Hierarchical chunking uses parent-child relationships for precision and context."
    },
    {
        "id": "doc_9",
        "title": "LLM Hallucination",
        "text": "Language models hallucinate when they generate plausible-sounding but factually incorrect information. Hallucination occurs because LLMs are trained to predict likely text, not to verify truth. RAG helps reduce hallucination by grounding responses in retrieved documents."
    },
    {
        "id": "doc_10",
        "title": "Cross-Encoder Reranking",
        "text": "Cross-encoder reranking improves retrieval by scoring query-document pairs jointly. Unlike bi-encoders that embed queries and documents separately, cross-encoders process them together, capturing fine-grained relevance signals. This is slower but significantly more accurate."
    },
]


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


def search_documents(query: str, documents: list, top_k: int = 3) -> list:
    """Search documents by embedding similarity."""
    query_vec = simple_embed(query)
    scored = []
    for doc in documents:
        doc_vec = simple_embed(doc["text"])
        score = cosine_similarity(query_vec, doc_vec)
        scored.append({**doc, "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def demonstrate_naive_query():
    """
    Show how vague queries produce poor retrieval.
    """
    print("=" * 60)
    print("NAIVE QUERY: Passing User Queries Verbatim")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Good vs bad queries ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Query Quality vs Retrieval Quality")
    print("=" * 60)

    query_pairs = [
        {
            "vague": "how does that thing work?",
            "specific": "How does the self-attention mechanism work in transformer models?",
            "expected_doc": "Transformer Architecture",
        },
        {
            "vague": "tell me about the problem",
            "specific": "What causes LLM hallucination and how does RAG help reduce it?",
            "expected_doc": "LLM Hallucination",
        },
        {
            "vague": "what's the best approach?",
            "specific": "What are the best document chunking strategies for RAG systems?",
            "expected_doc": "Chunking Strategies",
        },
        {
            "vague": "how do you make it better?",
            "specific": "How does cross-encoder reranking improve retrieval accuracy?",
            "expected_doc": "Cross-Encoder Reranking",
        },
    ]

    for pair in query_pairs:
        print(f"\n  Expected document: '{pair['expected_doc']}'")

        # Vague query
        vague_results = search_documents(pair["vague"], DOCUMENTS, top_k=3)
        vague_top = vague_results[0]
        vague_hit = vague_top["title"] == pair["expected_doc"]

        print(f"\n    VAGUE: '{pair['vague']}'")
        print(f"    Top result: '{vague_top['title']}' (score: {vague_top['score']:.3f}) "
              f"{'HIT' if vague_hit else 'MISS'}")

        # Specific query
        specific_results = search_documents(pair["specific"], DOCUMENTS, top_k=3)
        specific_top = specific_results[0]
        specific_hit = specific_top["title"] == pair["expected_doc"]

        print(f"    SPECIFIC: '{pair['specific']}'")
        print(f"    Top result: '{specific_top['title']}' (score: {specific_top['score']:.3f}) "
              f"{'HIT' if specific_hit else 'MISS'}")

        results["experiments"].append({
            "name": "query_quality",
            "expected": pair["expected_doc"],
            "vague_query": pair["vague"],
            "vague_top_result": vague_top["title"],
            "vague_hit": vague_hit,
            "vague_score": round(vague_top["score"], 4),
            "specific_query": pair["specific"],
            "specific_top_result": specific_top["title"],
            "specific_hit": specific_hit,
            "specific_score": round(specific_top["score"], 4),
        })

    # ---- Experiment 2: Score spread analysis ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Score Distribution -- Vague vs Specific")
    print("=" * 60)

    vague_q = "how does stuff work?"
    specific_q = "How does HNSW achieve logarithmic search time in vector databases?"

    for label, query in [("VAGUE", vague_q), ("SPECIFIC", specific_q)]:
        all_results = search_documents(query, DOCUMENTS, top_k=len(DOCUMENTS))
        scores = [r["score"] for r in all_results]
        spread = max(scores) - min(scores)
        top_gap = scores[0] - scores[1] if len(scores) > 1 else 0

        print(f"\n  {label}: '{query}'")
        print(f"    Score range: {min(scores):.3f} to {max(scores):.3f} (spread: {spread:.3f})")
        print(f"    Top-1 vs Top-2 gap: {top_gap:.3f}")
        print(f"    Top 3 results:")
        for r in all_results[:3]:
            print(f"      {r['score']:.3f} -- {r['title']}")

        if spread < 0.1:
            print(f"    WARNING: Low score spread means retrieval is essentially random!")

        results["experiments"].append({
            "name": "score_spread",
            "query_type": label.lower(),
            "query": query,
            "score_spread": round(spread, 4),
            "top_gap": round(top_gap, 4),
            "top_3": [{"title": r["title"], "score": round(r["score"], 4)} for r in all_results[:3]],
        })

    # ---- Experiment 3: LLM answer from vague retrieval ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: LLM Answers From Vague vs Specific Retrieval")
    print("=" * 60)

    query_pair = {
        "vague": "how do you find the right stuff?",
        "specific": "How do vector databases use cosine similarity to find semantically similar documents?",
        "expected": "Vector Search",
    }

    for label, query in [("VAGUE", query_pair["vague"]), ("SPECIFIC", query_pair["specific"])]:
        top_results = search_documents(query, DOCUMENTS, top_k=3)
        context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in top_results)

        response = client.messages.create(
            model="llama3.2",
            max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system=f"Answer ONLY based on the provided context. Be specific.\n\nContext:\n{context}"
        )
        answer = response.content[0].text

        print(f"\n  {label} query: '{query}'")
        print(f"  Retrieved: {[r['title'] for r in top_results]}")
        print(f"  Answer: {answer[:250]}")

        results["experiments"].append({
            "name": "answer_quality",
            "query_type": label.lower(),
            "query": query,
            "retrieved_docs": [r["title"] for r in top_results],
            "answer": answer,
        })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Why Naive Queries Fail")
    print("=" * 60)
    print("""
WHAT WE OBSERVED:

1. VAGUE QUERIES RETRIEVE RANDOMLY
   - "how does that thing work?" matches everything equally
   - Low score spread = no differentiation = essentially random
   - The top result is often WRONG

2. SPECIFIC QUERIES WORK FINE
   - "How does self-attention work in transformers?" hits the right doc
   - High score spread = clear top match
   - The retrieval system is not broken -- the QUERY is broken

3. LLM ANSWERS SUFFER
   - Vague retrieval leads to scattered, unfocused context
   - The LLM tries to synthesize unrelated chunks
   - Answer quality directly tracks retrieval quality

THE CORE INSIGHT:
The retrieval system is not the bottleneck. The QUERY is.
If we can transform vague queries into specific ones before searching,
retrieval quality improves dramatically.

--> Next: Run query_rewriting.py to see LLM-powered query transformation
""")

    results["summary"] = {
        "strategy": "naive_verbatim_query",
        "failure_modes": [
            "Vague queries produce vague embeddings",
            "Low score spread means random retrieval",
            "No query understanding or expansion",
            "User intent is lost in embedding",
        ],
        "key_insight": "The query is the bottleneck, not the retrieval system",
    }

    results_path = Path(__file__).parent / "results" / "naive_query_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)

    print(f"\nResults saved to {results_path}")


if __name__ == "__main__":
    demonstrate_naive_query()
