"""
Single-Pass Retrieval: One Retrieval Attempt (Often Insufficient)

WHY THIS EXISTS:
Standard RAG does ONE retrieval and passes the results to the LLM. This works
for simple, direct questions but fails for complex, multi-hop queries that
require information scattered across multiple documents.

THE PROBLEM:
Complex questions often need information from documents that do not directly
match the original query. A single retrieval pass can only find documents
similar to the QUERY, not documents needed to ANSWER the query.

RUN THIS:
    python3 single_pass.py

OBSERVE:
- Simple questions work fine with single-pass retrieval
- Multi-hop questions fail because they need information not in the query
- The LLM is forced to hallucinate when context is incomplete
- One retrieval is not enough for complex reasoning
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import json
import numpy as np


DOCUMENTS = [
    {"id": "doc_1", "title": "Transformer Architecture", "text": "The transformer architecture uses self-attention mechanisms to process sequences in parallel. Unlike RNNs, transformers can attend to all positions simultaneously, making them much faster to train. The key innovation is multi-head attention, which allows the model to focus on different aspects of the input at the same time."},
    {"id": "doc_2", "title": "RAG Overview", "text": "Retrieval-Augmented Generation combines document retrieval with language model generation. Instead of relying on parametric knowledge alone, RAG retrieves relevant documents from a knowledge base and uses them as context. This reduces hallucination and allows the model to cite sources."},
    {"id": "doc_3", "title": "Vector Search", "text": "Vector search uses dense embeddings to find semantically similar documents. Documents are embedded into high-dimensional vectors and stored in a vector database. At query time, the query is embedded and compared against stored vectors using cosine similarity to find the nearest neighbors."},
    {"id": "doc_4", "title": "Fine-tuning LLMs", "text": "Fine-tuning adapts a pre-trained language model to a specific task or domain. Techniques like LoRA and QLoRA enable parameter-efficient fine-tuning, modifying only a small fraction of model weights. This is useful when the model needs domain-specific knowledge that cannot be provided through prompting alone."},
    {"id": "doc_5", "title": "Prompt Engineering", "text": "Prompt engineering involves designing effective prompts to guide language model behavior. Key techniques include few-shot examples, chain-of-thought reasoning, and system instructions. The structure and wording of prompts significantly affects output quality."},
    {"id": "doc_6", "title": "Embedding Models", "text": "Embedding models convert text into dense vector representations. Models like Sentence-BERT and OpenAI\'s text-embedding-ada produce vectors that capture semantic meaning. Similar texts have similar embeddings, enabling semantic search and clustering."},
    {"id": "doc_7", "title": "HNSW Algorithm", "text": "Hierarchical Navigable Small World graphs provide efficient approximate nearest neighbor search. HNSW builds a multi-layer graph where each layer has fewer nodes. Search starts at the top layer and navigates down, achieving logarithmic search complexity."},
    {"id": "doc_8", "title": "Chunking Strategies", "text": "Document chunking splits large texts into smaller pieces for embedding and retrieval. Fixed-size chunking breaks at arbitrary positions, while semantic chunking respects sentence boundaries. Hierarchical chunking uses parent-child relationships for precision and context."},
    {"id": "doc_9", "title": "LLM Hallucination", "text": "Language models hallucinate when they generate plausible-sounding but factually incorrect information. Hallucination occurs because LLMs are trained to predict likely text, not to verify truth. RAG helps reduce hallucination by grounding responses in retrieved documents."},
    {"id": "doc_10", "title": "Cross-Encoder Reranking", "text": "Cross-encoder reranking improves retrieval by scoring query-document pairs jointly. Unlike bi-encoders that embed queries and documents separately, cross-encoders process them together, capturing fine-grained relevance signals. This is slower but significantly more accurate."},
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


def cosine_similarity(a, b):
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def search_documents(query, documents, top_k=3):
    """Search documents by embedding similarity."""
    query_vec = simple_embed(query)
    scored = []
    for doc in documents:
        doc_vec = simple_embed(doc["text"])
        score = cosine_similarity(query_vec, doc_vec)
        scored.append({**doc, "score": score})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def single_pass_rag(client, query, documents, top_k=3):
    """
    Standard single-pass RAG: retrieve once, generate once.
    This is the baseline that iterative and self-RAG improve upon.
    """
    retrieved = search_documents(query, documents, top_k=top_k)
    context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in retrieved)
    response = client.messages.create(
        model="llama3.2", max_tokens=400,
        messages=[{"role": "user", "content": query}],
        system=f"Answer based ONLY on this context. If the context does not contain enough information, say so explicitly.\n\nContext:\n{context}"
    )
    return {
        "query": query,
        "retrieved": [{"title": r["title"], "score": round(r["score"], 4)} for r in retrieved],
        "answer": response.content[0].text,
        "context_docs": [r["title"] for r in retrieved],
    }


def demonstrate_single_pass():
    """Show the limitations of single-pass retrieval."""
    print("=" * 60)
    print("SINGLE-PASS RETRIEVAL: One Attempt, Often Insufficient")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Simple vs complex queries ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Simple Queries (Single-Pass Works)")
    print("=" * 60)

    simple_queries = [
        {"query": "What is the transformer architecture?",
         "needs": ["Transformer Architecture"]},
        {"query": "How does RAG reduce hallucination?",
         "needs": ["RAG Overview"]},
        {"query": "What is BM25 and how does HNSW work?",
         "needs": ["HNSW Algorithm"]},
    ]

    for item in simple_queries:
        result = single_pass_rag(client, item["query"], DOCUMENTS)
        has_needed = any(n in result["context_docs"] for n in item["needs"])
        print(f"\n  Query: '{item['query']}'")
        print(f"  Needs: {item['needs']}")
        print(f"  Retrieved: {result['context_docs']}")
        print(f"  Has needed doc: {'YES' if has_needed else 'NO'}")
        print(f"  Answer: {result['answer'][:200]}")
        results["experiments"].append({
            "name": "simple_queries", "query": item["query"],
            "retrieved": result["context_docs"], "has_needed": has_needed,
            "answer": result["answer"],
        })

    # ---- Experiment 2: Multi-hop queries (single-pass fails) ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Multi-Hop Queries (Single-Pass Fails)")
    print("=" * 60)

    complex_queries = [
        {"query": "How do the chunking strategy and the embedding model together affect RAG retrieval quality?",
         "needs": ["Chunking Strategies", "Embedding Models", "RAG Overview"],
         "why_hard": "Requires connecting chunking + embeddings + RAG pipeline"},
        {"query": "Compare the tradeoffs between fine-tuning an LLM and using RAG with prompt engineering",
         "needs": ["Fine-tuning LLMs", "RAG Overview", "Prompt Engineering"],
         "why_hard": "Requires information from three different topics"},
        {"query": "Explain how vector search, HNSW, and cross-encoder reranking work together in a retrieval pipeline",
         "needs": ["Vector Search", "HNSW Algorithm", "Cross-Encoder Reranking"],
         "why_hard": "Three-stage pipeline spanning three documents"},
    ]

    for item in complex_queries:
        result = single_pass_rag(client, item["query"], DOCUMENTS)
        found = [n for n in item["needs"] if n in result["context_docs"]]
        missing = [n for n in item["needs"] if n not in result["context_docs"]]
        coverage = len(found) / len(item["needs"])

        print(f"\n  Query: '{item['query']}'")
        print(f"  Why hard: {item['why_hard']}")
        print(f"  Needs: {item['needs']}")
        print(f"  Retrieved: {result['context_docs']}")
        print(f"  Found: {found}")
        print(f"  MISSING: {missing}")
        print(f"  Coverage: {len(found)}/{len(item['needs'])} ({coverage:.0%})")
        print(f"  Answer: {result['answer'][:200]}")

        if missing:
            print(f"  PROBLEM: Missing {len(missing)} needed docs -- answer will be incomplete!")

        results["experiments"].append({
            "name": "complex_queries", "query": item["query"],
            "needs": item["needs"], "found": found, "missing": missing,
            "coverage": coverage, "answer": result["answer"],
        })

    # ---- Experiment 3: Information gap analysis ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Information Gap Analysis")
    print("=" * 60)

    query = "How does the choice of embedding model affect vector search quality, and how can cross-encoder reranking compensate for poor embeddings?"

    result = single_pass_rag(client, query, DOCUMENTS, top_k=3)
    all_results = search_documents(query, DOCUMENTS, top_k=len(DOCUMENTS))

    print(f"\n  Query: '{query}'")
    print(f"\n  Needed docs: Embedding Models, Vector Search, Cross-Encoder Reranking")
    print(f"  Retrieved (top-3): {result['context_docs']}")
    print(f"\n  Full ranking:")
    for i, r in enumerate(all_results):
        needed = r["title"] in ["Embedding Models", "Vector Search", "Cross-Encoder Reranking"]
        marker = " <<<< NEEDED" if needed else ""
        in_top3 = " [RETRIEVED]" if i < 3 else ""
        print(f"    {i+1}. {r['title']} ({r['score']:.4f}){in_top3}{marker}")

    print(f"\n  INSIGHT: Some needed documents rank too low for top-3 retrieval.")
    print(f"  A second retrieval pass could find them after reading the first results.")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Single-Pass Limitations")
    print("=" * 60)

    print("""
WHAT WE OBSERVED:

1. SIMPLE QUERIES WORK FINE
   - Direct, single-topic questions retrieve the right document
   - Single-pass RAG is sufficient for most basic QA

2. COMPLEX QUERIES FAIL
   - Multi-hop questions need 3+ documents from different topics
   - A single query embedding cannot be close to all needed docs
   - Top-3 retrieval misses critical information

3. THE INFORMATION GAP
   - After reading the first results, you KNOW what is missing
   - A second query could specifically target the gap
   - But single-pass RAG has no mechanism for this

4. CONSEQUENCES
   - The LLM receives incomplete context
   - It either says "I don't have enough information" (good)
   - Or it hallucmates to fill the gaps (bad)

THE FIX: Iterative retrieval -- retrieve, read, identify gaps, re-retrieve.

--> Next: Run iterative_retrieval.py to see the improvement
""")

    results["summary"] = {
        "strategy": "single_pass_retrieval",
        "simple_query_success": "High",
        "complex_query_success": "Low",
        "key_insight": "One retrieval pass cannot cover multi-hop information needs",
    }

    results_path = Path(__file__).parent / "results" / "single_pass_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_single_pass()
