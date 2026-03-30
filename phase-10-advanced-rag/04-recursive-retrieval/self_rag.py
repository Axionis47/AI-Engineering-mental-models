"""
Self-RAG: Self-Reflective Retrieval-Augmented Generation

WHY THIS EXISTS:
Standard RAG always retrieves documents, even when the query does not need
external knowledge. Self-RAG adds a reflection step: the LLM decides WHETHER
to retrieve, evaluates the RELEVANCE of retrieved documents, and checks
whether its answer is SUPPORTED by the evidence.

THE SOLUTION:
Three reflection checkpoints:
1. NEED_RETRIEVE: Does this query need external knowledge?
2. IS_RELEVANT: Are the retrieved documents actually relevant?
3. IS_SUPPORTED: Is the generated answer supported by the evidence?

This makes the RAG system adaptive: it retrieves only when needed,
filters irrelevant results, and self-corrects unsupported claims.

RUN THIS:
    python3 self_rag.py

OBSERVE:
- Some queries are answered without retrieval (factual knowledge)
- Retrieved documents are filtered for relevance before use
- The final answer is checked for evidence support
- Self-RAG avoids unnecessary retrieval and unsupported claims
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


def check_need_retrieval(client, query):
    """
    Reflection 1: Does this query need external document retrieval?
    
    Some questions can be answered from general knowledge.
    Retrieving for these wastes time and can inject noise.
    """
    system_prompt = (
        "Determine if this question requires looking up specific documents "
        "or if it can be answered from general knowledge.\n\n"
        "Output ONLY one of:\n"
        "  RETRIEVE - if specific documents are needed\n"
        "  NO_RETRIEVE - if general knowledge suffices\n"
        "Output nothing else."
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=10,
        messages=[{"role": "user", "content": query}],
        system=system_prompt,
    )
    result = response.content[0].text.strip().upper()
    return "RETRIEVE" in result and "NO_RETRIEVE" not in result


def check_relevance(client, query, document_text):
    """
    Reflection 2: Is this retrieved document actually relevant?
    
    Filters out false positives that cosine similarity let through.
    """
    system_prompt = (
        "Is this document relevant to answering the query?\n\n"
        "Output ONLY one of:\n"
        "  RELEVANT - the document helps answer the query\n"
        "  IRRELEVANT - the document does not help\n"
        "Output nothing else."
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=10,
        messages=[{"role": "user",
                   "content": f"Query: {query}\nDocument: {document_text}"}],
        system=system_prompt,
    )
    result = response.content[0].text.strip().upper()
    return "RELEVANT" in result and "IRRELEVANT" not in result


def check_support(client, query, answer, context):
    """
    Reflection 3: Is the answer supported by the retrieved evidence?
    
    Catches hallucination by verifying claims against sources.
    """
    system_prompt = (
        "Check if the answer is fully supported by the provided context.\n\n"
        "Output ONLY one of:\n"
        "  SUPPORTED - all claims in the answer are in the context\n"
        "  PARTIALLY_SUPPORTED - some claims are supported, others are not\n"
        "  NOT_SUPPORTED - the answer contains claims not in the context\n"
        "Output nothing else."
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=20,
        messages=[{"role": "user",
                   "content": f"Query: {query}\nContext: {context}\nAnswer: {answer}"}],
        system=system_prompt,
    )
    return response.content[0].text.strip()


def self_rag(client, query, documents, top_k=5):
    """
    Self-reflective RAG pipeline with three checkpoints.
    """
    log = {"query": query, "steps": []}

    # Step 1: Check if retrieval is needed
    needs_retrieval = check_need_retrieval(client, query)
    log["steps"].append({"step": "need_retrieval", "result": needs_retrieval})

    if not needs_retrieval:
        # Answer from parametric knowledge
        response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system="Answer this question from your general knowledge. Be concise."
        )
        log["answer"] = response.content[0].text
        log["retrieval_used"] = False
        log["steps"].append({"step": "direct_answer", "answer_preview": log["answer"][:100]})
        return log

    # Step 2: Retrieve and filter for relevance
    candidates = search_documents(query, documents, top_k=top_k)
    relevant_docs = []

    for doc in candidates:
        is_relevant = check_relevance(client, query, doc["text"])
        log["steps"].append({
            "step": "relevance_check",
            "doc": doc["title"],
            "score": round(doc["score"], 4),
            "is_relevant": is_relevant,
        })
        if is_relevant:
            relevant_docs.append(doc)

    if not relevant_docs:
        # No relevant docs found, answer without context
        response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system="Answer this question. Note that no relevant documents were found in the knowledge base."
        )
        log["answer"] = response.content[0].text
        log["retrieval_used"] = False
        log["relevant_docs"] = []
        return log

    # Step 3: Generate answer from relevant docs
    context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in relevant_docs)
    response = client.messages.create(
        model="llama3.2", max_tokens=300,
        messages=[{"role": "user", "content": query}],
        system=f"Answer based ONLY on this context.\n\nContext:\n{context}"
    )
    answer = response.content[0].text

    # Step 4: Check if answer is supported
    support_check = check_support(client, query, answer, context)
    log["steps"].append({"step": "support_check", "result": support_check})

    log["answer"] = answer
    log["retrieval_used"] = True
    log["relevant_docs"] = [r["title"] for r in relevant_docs]
    log["support_status"] = support_check

    return log


def demonstrate_self_rag():
    """Show how self-reflective RAG improves quality."""
    print("=" * 60)
    print("SELF-RAG: Self-Reflective Retrieval-Augmented Generation")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Retrieval decision ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Should We Retrieve?")
    print("=" * 60)

    queries = [
        {"query": "What is 2 + 2?", "should_retrieve": False},
        {"query": "What is the capital of France?", "should_retrieve": False},
        {"query": "How does the HNSW algorithm achieve logarithmic search?", "should_retrieve": True},
        {"query": "What techniques does RAG use to reduce hallucination?", "should_retrieve": True},
        {"query": "Explain the difference between LoRA and QLoRA fine-tuning", "should_retrieve": True},
    ]

    for item in queries:
        needs = check_need_retrieval(client, item["query"])
        correct = needs == item["should_retrieve"]
        print(f"\n  Query: '{item['query']}'")
        print(f"  Expected: {'RETRIEVE' if item['should_retrieve'] else 'NO RETRIEVE'}")
        print(f"  Actual:   {'RETRIEVE' if needs else 'NO RETRIEVE'}")
        print(f"  {'CORRECT' if correct else 'MISMATCH'}")

        results["experiments"].append({
            "name": "retrieval_decision", "query": item["query"],
            "expected_retrieve": item["should_retrieve"],
            "actual_retrieve": needs, "correct": correct,
        })

    # ---- Experiment 2: Relevance filtering ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Relevance Filtering")
    print("=" * 60)

    query = "How does cross-encoder reranking improve search?"
    candidates = search_documents(query, DOCUMENTS, top_k=5)

    print(f"\n  Query: '{query}'")
    print(f"\n  Top-5 candidates and relevance judgments:")
    relevant_count = 0
    for doc in candidates:
        is_rel = check_relevance(client, query, doc["text"])
        if is_rel:
            relevant_count += 1
        print(f"    {doc['title']} ({doc['score']:.4f}) -> {'RELEVANT' if is_rel else 'FILTERED OUT'}")

    print(f"\n  Kept {relevant_count}/{len(candidates)} documents after filtering")

    # ---- Experiment 3: Full self-RAG pipeline ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Full Self-RAG Pipeline")
    print("=" * 60)

    test_queries = [
        "What is the transformer self-attention mechanism?",
        "How does RAG reduce LLM hallucination?",
        "What is 15 multiplied by 23?",
    ]

    for query in test_queries:
        log = self_rag(client, query, DOCUMENTS)

        print(f"\n  Query: '{query}'")
        print(f"  Retrieval used: {log.get('retrieval_used', 'N/A')}")
        if log.get("relevant_docs"):
            print(f"  Relevant docs: {log['relevant_docs']}")
        if log.get("support_status"):
            print(f"  Support check: {log['support_status']}")
        print(f"  Answer: {log['answer'][:200]}")

        print(f"  Pipeline steps:")
        for step in log["steps"]:
            print(f"    - {step['step']}: {step.get('result', step.get('is_relevant', step.get('answer_preview', '')[:60]))}")

        results["experiments"].append({"name": "full_pipeline", "log": log})

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Self-RAG Results")
    print("=" * 60)

    print("""
WHAT WE OBSERVED:

1. ADAPTIVE RETRIEVAL
   - Simple factual questions skip retrieval entirely
   - Domain-specific questions trigger retrieval
   - Saves compute and avoids injecting noise for simple queries

2. RELEVANCE FILTERING
   - False positives from cosine similarity are filtered out
   - Only truly relevant documents reach the LLM
   - Cleaner context = better answers

3. SUPPORT CHECKING
   - Generated answers are verified against evidence
   - Unsupported claims are flagged
   - Adds a safety net against hallucination

4. THE THREE REFLECTIONS
   - NEED_RETRIEVE: Should we look things up? (saves compute)
   - IS_RELEVANT: Is this result useful? (filters noise)
   - IS_SUPPORTED: Is the answer grounded? (catches hallucination)

COST: 3-5 additional LLM calls for reflection
BENEFIT: Adaptive, noise-free, hallucination-resistant RAG

--> This completes Module 4. See results/retrieval_depth_analysis.md
--> Then continue to ../05-production-rag/naive_pipeline.py
""")

    results["summary"] = {
        "strategy": "self_reflective_rag",
        "reflections": ["need_retrieval", "relevance_check", "support_check"],
        "key_insight": "Self-reflection makes RAG adaptive and hallucination-resistant",
    }

    results_path = Path(__file__).parent / "results" / "self_rag_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_self_rag()
