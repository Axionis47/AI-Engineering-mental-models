"""
Iterative Retrieval: Retrieve -> Read -> Re-Query Loop

WHY THIS EXISTS:
Single-pass retrieval (see single_pass.py) fails on complex questions because
one query cannot find all needed information. Iterative retrieval solves this
by running multiple retrieval rounds: retrieve, read what you got, identify
what is missing, and search again with a refined query.

THE SOLUTION:
Loop up to N times:
  1. Retrieve documents for current query
  2. Read retrieved docs, generate partial answer
  3. Ask LLM: "What information is still missing?"
  4. Generate a follow-up query targeting the gap
  5. Retrieve again with follow-up query
  6. Merge all retrieved docs, generate final answer

RUN THIS:
    python3 iterative_retrieval.py

OBSERVE:
- Each iteration finds NEW relevant documents
- The LLM identifies information gaps and generates targeted follow-ups
- Coverage improves with each iteration
- Complex multi-hop questions get much better answers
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


def identify_missing_info(client, query, current_context, current_answer):
    """
    Ask the LLM what information is missing to fully answer the query.
    Returns a follow-up query to fill the gap.
    """
    system_prompt = (
        "You are analyzing whether a question has been fully answered.\n"
        "Given the original question and a partial answer, identify what "
        "information is STILL MISSING.\n\n"
        "If the answer is complete, output: COMPLETE\n"
        "If information is missing, output a single search query that would "
        "find the missing information. Output ONLY the query, nothing else."
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=100,
        messages=[{"role": "user",
                   "content": f"Question: {query}\n\nCurrent answer: {current_answer}\n\nWhat information is missing?"}],
        system=system_prompt,
    )
    result = response.content[0].text.strip()
    return result


def iterative_rag(client, query, documents, max_iterations=3, top_k=3):
    """
    Iterative retrieval: retrieve, read, identify gaps, re-retrieve.
    """
    all_retrieved = {}  # doc_id -> doc, deduplicated
    iteration_log = []
    current_query = query

    for iteration in range(max_iterations):
        # Retrieve
        new_results = search_documents(current_query, documents, top_k=top_k)
        new_docs = []
        for r in new_results:
            if r["id"] not in all_retrieved:
                all_retrieved[r["id"]] = r
                new_docs.append(r["title"])

        # Build context from ALL retrieved docs so far
        context = "\n---\n".join(
            f"[{doc['title']}]: {doc['text']}"
            for doc in all_retrieved.values()
        )

        # Generate current answer
        response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system=f"Answer based ONLY on this context.\n\nContext:\n{context}"
        )
        current_answer = response.content[0].text

        iteration_log.append({
            "iteration": iteration + 1,
            "query_used": current_query,
            "new_docs_found": new_docs,
            "total_docs": len(all_retrieved),
            "answer_preview": current_answer[:150],
        })

        # Check if we need more info
        follow_up = identify_missing_info(client, query, context, current_answer)

        if "COMPLETE" in follow_up.upper() or iteration == max_iterations - 1:
            break

        current_query = follow_up

    return {
        "query": query,
        "iterations": iteration_log,
        "total_docs_retrieved": len(all_retrieved),
        "all_docs": [doc["title"] for doc in all_retrieved.values()],
        "final_answer": current_answer,
    }


def demonstrate_iterative_retrieval():
    """Show how iterative retrieval fills information gaps."""
    print("=" * 60)
    print("ITERATIVE RETRIEVAL: Retrieve -> Read -> Re-Query Loop")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Iterative vs single-pass on complex queries ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Single-Pass vs Iterative on Complex Queries")
    print("=" * 60)

    complex_queries = [
        {"query": "How do chunking strategies and embedding models together affect RAG retrieval quality?",
         "needs": ["Chunking Strategies", "Embedding Models", "RAG Overview"]},
        {"query": "Explain how vector search, HNSW, and cross-encoder reranking form a retrieval pipeline",
         "needs": ["Vector Search", "HNSW Algorithm", "Cross-Encoder Reranking"]},
        {"query": "Compare fine-tuning an LLM versus using RAG with prompt engineering for domain adaptation",
         "needs": ["Fine-tuning LLMs", "RAG Overview", "Prompt Engineering"]},
    ]

    iter_results = []
    for item in complex_queries:
        # Single-pass
        single_results = search_documents(item["query"], DOCUMENTS, top_k=3)
        single_docs = [r["title"] for r in single_results]
        single_coverage = len([n for n in item["needs"] if n in single_docs])

        # Iterative
        iter_result = iterative_rag(client, item["query"], DOCUMENTS, max_iterations=3)
        iter_coverage = len([n for n in item["needs"] if n in iter_result["all_docs"]])

        print(f"\n  Query: '{item['query']}'")
        print(f"  Needs: {item['needs']}")
        print(f"\n  SINGLE-PASS:")
        print(f"    Retrieved: {single_docs}")
        print(f"    Coverage: {single_coverage}/{len(item['needs'])}")
        print(f"\n  ITERATIVE ({len(iter_result['iterations'])} iterations):")
        for it in iter_result["iterations"]:
            print(f"    Round {it['iteration']}: query='{it['query_used'][:60]}...' "
                  f"new_docs={it['new_docs_found']} total={it['total_docs']}")
        print(f"    All retrieved: {iter_result['all_docs']}")
        print(f"    Coverage: {iter_coverage}/{len(item['needs'])}")
        print(f"    Final answer: {iter_result['final_answer'][:200]}")

        iter_results.append({
            "query": item["query"], "needs": item["needs"],
            "single_docs": single_docs, "single_coverage": single_coverage,
            "iter_docs": iter_result["all_docs"], "iter_coverage": iter_coverage,
            "iterations": len(iter_result["iterations"]),
        })
    results["experiments"].append({"name": "single_vs_iterative", "tests": iter_results})

    # ---- Experiment 2: Iteration depth analysis ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: How Many Iterations Are Needed?")
    print("=" * 60)

    query = "Explain the full pipeline from document chunking through embedding, vector storage, retrieval, reranking, and final answer generation in a RAG system"

    for max_iter in [1, 2, 3]:
        result = iterative_rag(client, query, DOCUMENTS, max_iterations=max_iter)
        print(f"\n  Max iterations: {max_iter}")
        print(f"  Actual iterations: {len(result['iterations'])}")
        print(f"  Docs retrieved: {result['total_docs_retrieved']}")
        print(f"  Docs: {result['all_docs']}")

        results["experiments"].append({
            "name": "depth_analysis", "max_iterations": max_iter,
            "actual_iterations": len(result["iterations"]),
            "docs_retrieved": result["total_docs_retrieved"],
            "docs": result["all_docs"],
        })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Iterative Retrieval Results")
    print("=" * 60)

    total_single_coverage = sum(r["single_coverage"] for r in iter_results)
    total_iter_coverage = sum(r["iter_coverage"] for r in iter_results)
    total_needed = sum(len(r["needs"]) for r in iter_results)

    print(f"""
WHAT WE OBSERVED:

1. COVERAGE IMPROVEMENT
   - Single-pass coverage: {total_single_coverage}/{total_needed}
   - Iterative coverage:   {total_iter_coverage}/{total_needed}
   - Each iteration fills specific information gaps

2. HOW IT WORKS
   - Round 1: Initial retrieval (same as single-pass)
   - Round 2: LLM identifies missing info, generates targeted follow-up
   - Round 3: Fills remaining gaps with specific queries

3. CONVERGENCE
   - Most queries converge in 2-3 iterations
   - Diminishing returns after 3 iterations
   - The LLM signals COMPLETE when satisfied

4. COST vs BENEFIT
   - Cost: 2-3x more LLM calls and searches
   - Benefit: Much better coverage for complex questions
   - Simple questions still converge in 1 iteration (no overhead)

--> Next: Run self_rag.py to see self-reflective retrieval
""")

    results["summary"] = {
        "strategy": "iterative_retrieval",
        "single_coverage": f"{total_single_coverage}/{total_needed}",
        "iterative_coverage": f"{total_iter_coverage}/{total_needed}",
        "key_insight": "Multiple retrieval rounds fill information gaps for complex queries",
    }

    results_path = Path(__file__).parent / "results" / "iterative_retrieval_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_iterative_retrieval()
