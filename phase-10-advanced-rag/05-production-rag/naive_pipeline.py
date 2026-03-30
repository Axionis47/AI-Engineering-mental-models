"""
Naive RAG Pipeline: Minimal Implementation

WHY THIS EXISTS:
This is the simplest possible RAG pipeline: embed query, search, stuff
context into prompt, generate. It establishes the baseline that the
production pipeline improves upon. Every advanced technique in this
phase addresses a specific failure mode of this naive pipeline.

THE PROBLEM:
This pipeline has no query rewriting, no reranking, no iterative retrieval,
no evaluation. It takes whatever query comes in, retrieves whatever scores
highest, and generates whatever the LLM produces. Every failure mode we
studied in modules 1-4 is present here.

RUN THIS:
    python3 naive_pipeline.py

OBSERVE:
- The pipeline works for simple queries
- It fails silently on complex queries (wrong context, no feedback)
- There is no quality signal -- you cannot tell if the answer is good
- This is what most tutorials teach, and it is not production-ready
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


def naive_rag_pipeline(client, query, documents, top_k=3):
    """
    The simplest possible RAG pipeline.
    
    Steps:
    1. Embed query (using simple_embed)
    2. Search documents (cosine similarity top-k)
    3. Stuff context into prompt
    4. Generate answer
    
    No query rewriting. No reranking. No evaluation.
    """
    # Step 1-2: Retrieve
    retrieved = search_documents(query, documents, top_k=top_k)

    # Step 3: Build context
    context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in retrieved)

    # Step 4: Generate
    response = client.messages.create(
        model="llama3.2", max_tokens=400,
        messages=[{"role": "user", "content": query}],
        system=f"Answer based on this context.\n\nContext:\n{context}"
    )
    answer = response.content[0].text

    return {
        "query": query,
        "retrieved": [{"title": r["title"], "score": round(r["score"], 4)} for r in retrieved],
        "answer": answer,
        "context_length": len(context),
        "pipeline": "naive",
    }


def demonstrate_naive_pipeline():
    """Show the naive RAG pipeline and its limitations."""
    print("=" * 60)
    print("NAIVE RAG PIPELINE: Minimal Implementation")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Run pipeline on various queries ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Running the Naive Pipeline")
    print("=" * 60)

    test_queries = [
        {"query": "What is the transformer architecture?",
         "type": "simple", "expected": "Transformer Architecture"},
        {"query": "how does that thing work?",
         "type": "vague", "expected": "Transformer Architecture"},
        {"query": "How do chunking, embeddings, and reranking work together in RAG?",
         "type": "complex", "expected": "multiple docs needed"},
        {"query": "LoRA QLoRA parameter efficient",
         "type": "keyword-heavy", "expected": "Fine-tuning LLMs"},
        {"query": "What are the tradeoffs between speed and accuracy in vector search?",
         "type": "nuanced", "expected": "HNSW Algorithm"},
    ]

    pipeline_results = []
    for item in test_queries:
        result = naive_rag_pipeline(client, item["query"], DOCUMENTS)

        print(f"\n  [{item['type'].upper()}] Query: '{item['query']}'")
        print(f"  Expected: {item['expected']}")
        print(f"  Retrieved: {[r['title'] for r in result['retrieved']]}")
        print(f"  Answer: {result['answer'][:200]}")

        pipeline_results.append({**result, "query_type": item["type"], "expected": item["expected"]})
    results["experiments"].append({"name": "naive_runs", "results": pipeline_results})

    # ---- Failure mode analysis ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Failure Mode Catalogue")
    print("=" * 60)

    failure_modes = [
        {"mode": "Vague Query", "symptom": "Retrieves random documents",
         "fix": "Query rewriting (Module 2)"},
        {"mode": "False Positives", "symptom": "Irrelevant docs in top-k",
         "fix": "Cross-encoder reranking (Module 3)"},
        {"mode": "Keyword Miss", "symptom": "Exact terms not matched by embeddings",
         "fix": "Hybrid BM25+vector search (Module 3)"},
        {"mode": "Incomplete Coverage", "symptom": "Complex query needs 3+ docs, gets 1",
         "fix": "Iterative retrieval (Module 4)"},
        {"mode": "No Quality Signal", "symptom": "Cannot tell if answer is good or bad",
         "fix": "RAG evaluation (Module 5)"},
        {"mode": "Always Retrieves", "symptom": "Wastes time on simple factual queries",
         "fix": "Self-RAG adaptive retrieval (Module 4)"},
    ]

    for fm in failure_modes:
        print(f"\n  FAILURE: {fm['mode']}")
        print(f"  Symptom: {fm['symptom']}")
        print(f"  Fix:     {fm['fix']}")

    results["experiments"].append({"name": "failure_modes", "modes": failure_modes})

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Why This Pipeline Is Not Production-Ready")
    print("=" * 60)

    print("""
THE NAIVE PIPELINE:

  Query -> Embed -> Top-K Search -> Stuff Context -> Generate

WHAT IT GETS RIGHT:
  - Simple, easy to implement
  - Works for direct, specific queries
  - Fast (no extra LLM calls)

WHAT IT GETS WRONG:
  - No query understanding (vague queries fail)
  - No relevance filtering (false positives pollute context)
  - No keyword matching (misses exact terms)
  - No multi-hop reasoning (complex queries get partial answers)
  - No quality evaluation (silent failures)
  - No adaptive behavior (always retrieves, even when unnecessary)

EVERY MODULE IN THIS PHASE FIXES ONE OF THESE PROBLEMS:
  Module 1: Chunking quality
  Module 2: Query engineering
  Module 3: Reranking and hybrid search
  Module 4: Recursive retrieval
  Module 5: Full pipeline + evaluation

--> Next: Run production_pipeline.py to see all improvements combined
""")

    results["summary"] = {
        "strategy": "naive_rag_pipeline",
        "strengths": ["Simple", "Fast", "Works for basic queries"],
        "weaknesses": ["No query rewriting", "No reranking", "No evaluation",
                       "No iterative retrieval", "No keyword matching"],
        "key_insight": "Every advanced RAG technique fixes a specific naive pipeline failure",
    }

    results_path = Path(__file__).parent / "results" / "naive_pipeline_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_naive_pipeline()
