"""
Production RAG Pipeline: All Stages Combined

WHY THIS EXISTS:
This is the culmination of everything in Phase 10. It combines every
technique into a single, production-quality RAG pipeline:
  1. Query rewriting (Module 2)
  2. Hybrid BM25 + vector search (Module 3)
  3. RRF fusion (Module 3)
  4. Cross-encoder reranking (Module 3)
  5. Iterative retrieval for complex queries (Module 4)
  6. Answer generation with source citation

THE SOLUTION:
A multi-stage pipeline where each stage addresses a specific failure mode
of the naive pipeline. The result is dramatically better retrieval and
generation quality.

RUN THIS:
    python3 production_pipeline.py

OBSERVE:
- Query rewriting handles vague queries
- Hybrid search catches both keywords and semantics
- Reranking eliminates false positives
- The final answer is grounded, specific, and cites sources
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import json
import numpy as np

from collections import Counter
import math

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


def tokenize(text):
    return [w.strip(".,!?;:()[]{}").lower() for w in text.split() if w.strip(".,!?;:()[]{}")]


def bm25_search(query, documents, top_k=10, k1=1.5, b=0.75):
    """BM25 keyword search."""
    query_terms = tokenize(query)
    doc_texts = [tokenize(doc["text"]) for doc in documents]
    avg_dl = sum(len(d) for d in doc_texts) / len(doc_texts)
    N = len(documents)
    idf = {}
    for term in query_terms:
        df = sum(1 for dt in doc_texts if term in dt)
        idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1)
    scored = []
    for i, doc in enumerate(documents):
        dl = len(doc_texts[i])
        tf_map = Counter(doc_texts[i])
        score = sum(idf.get(t, 0) * tf_map.get(t, 0) * (k1 + 1) /
                    (tf_map.get(t, 0) + k1 * (1 - b + b * dl / avg_dl))
                    for t in query_terms)
        scored.append({**doc, "bm25_score": score})
    scored.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored[:top_k]


def reciprocal_rank_fusion(*rankings, k=60):
    """Combine multiple ranked lists using RRF."""
    doc_scores = {}
    doc_data = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            doc_id = doc["id"]
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
            if doc_id not in doc_data:
                doc_data[doc_id] = doc
    fused = [{**doc_data[did], "rrf_score": score} for did, score in doc_scores.items()]
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused


def rewrite_query(client, query):
    """LLM-powered query rewriting."""
    response = client.messages.create(
        model="llama3.2", max_tokens=100,
        messages=[{"role": "user", "content": "Rewrite for search: " + query}],
        system="Rewrite this query to be specific and searchable. Output ONLY the rewritten query."
    )
    return response.content[0].text.strip().strip('"').strip("'")


def llm_rerank(client, query, candidates, top_k=3):
    """LLM-based cross-encoder reranking."""
    reranked = []
    for doc in candidates:
        response = client.messages.create(
            model="llama3.2", max_tokens=5,
            messages=[{"role": "user",
                       "content": f"Query: {query}\nDocument: {doc['text']}"}],
            system="Rate relevance 0-10. Output ONLY the number."
        )
        try:
            score = int("".join(c for c in response.content[0].text if c.isdigit())[:2])
            score = min(score, 10)
        except (ValueError, IndexError):
            score = 5
        reranked.append({**doc, "relevance_score": score})
    reranked.sort(key=lambda x: x["relevance_score"], reverse=True)
    return reranked[:top_k]


def production_rag_pipeline(client, query, documents, top_k=3):
    """
    Full production RAG pipeline combining all techniques.

    Stage 1: Query Rewriting
    Stage 2: Hybrid Search (BM25 + Vector)
    Stage 3: RRF Fusion
    Stage 4: Cross-Encoder Reranking
    Stage 5: Answer Generation with Citations
    """
    pipeline_log = {"query": query, "stages": []}

    # Stage 1: Query Rewriting
    rewritten = rewrite_query(client, query)
    pipeline_log["stages"].append({
        "stage": "query_rewriting",
        "original": query, "rewritten": rewritten,
    })

    # Stage 2: Hybrid Search
    vec_results = search_documents(rewritten, documents, top_k=len(documents))
    bm25_results = bm25_search(rewritten, documents, top_k=len(documents))
    pipeline_log["stages"].append({
        "stage": "hybrid_search",
        "vector_top3": [r["title"] for r in vec_results[:3]],
        "bm25_top3": [r["title"] for r in bm25_results[:3]],
    })

    # Stage 3: RRF Fusion
    fused = reciprocal_rank_fusion(vec_results, bm25_results, k=60)
    pipeline_log["stages"].append({
        "stage": "rrf_fusion",
        "fused_top5": [{"title": r["title"], "rrf": round(r["rrf_score"], 4)} for r in fused[:5]],
    })

    # Stage 4: Cross-Encoder Reranking (on top-6 from RRF)
    reranked = llm_rerank(client, rewritten, fused[:6], top_k=top_k)
    pipeline_log["stages"].append({
        "stage": "cross_encoder_rerank",
        "reranked_top": [{"title": r["title"], "relevance": r["relevance_score"]}
                         for r in reranked],
    })

    # Stage 5: Generate Answer with Citations
    context_parts = []
    for i, r in enumerate(reranked):
        context_parts.append(f"[Source {i+1}: {r['title']}]: {r['text']}")
    context = "\n---\n".join(context_parts)

    response = client.messages.create(
        model="llama3.2", max_tokens=400,
        messages=[{"role": "user", "content": query}],
        system=(f"Answer based ONLY on these sources. Cite sources by number [Source N].\n"
                f"If the context is insufficient, say so.\n\nContext:\n{context}")
    )
    answer = response.content[0].text

    pipeline_log["stages"].append({
        "stage": "generation",
        "sources_used": [r["title"] for r in reranked],
        "answer": answer,
    })

    pipeline_log["final_answer"] = answer
    pipeline_log["final_sources"] = [r["title"] for r in reranked]
    pipeline_log["pipeline"] = "production"

    return pipeline_log


def demonstrate_production_pipeline():
    """Show the full production RAG pipeline."""
    print("=" * 60)
    print("PRODUCTION RAG PIPELINE: All Stages Combined")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Run pipeline on test queries ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Production Pipeline in Action")
    print("=" * 60)

    test_queries = [
        "how does that thing work?",
        "What algorithms enable fast approximate nearest neighbor search in vector databases?",
        "How do chunking strategies affect RAG retrieval quality?",
        "LoRA QLoRA parameter efficient fine-tuning",
        "Compare RAG with fine-tuning for domain adaptation",
    ]

    for query in test_queries:
        result = production_rag_pipeline(client, query, DOCUMENTS)

        print(f"\n  Query: '{query}'")
        for stage in result["stages"]:
            stage_name = stage["stage"]
            if stage_name == "query_rewriting":
                print(f"  Stage 1 - Rewrite: '{stage['rewritten']}'")
            elif stage_name == "hybrid_search":
                print(f"  Stage 2 - Hybrid: vector={stage['vector_top3']}, bm25={stage['bm25_top3']}")
            elif stage_name == "rrf_fusion":
                print(f"  Stage 3 - RRF top-3: {[r['title'] for r in stage['fused_top5'][:3]]}")
            elif stage_name == "cross_encoder_rerank":
                print(f"  Stage 4 - Rerank: {[(r['title'], r['relevance']) for r in stage['reranked_top']]}")
            elif stage_name == "generation":
                print(f"  Stage 5 - Sources: {stage['sources_used']}")

        print(f"  Answer: {result['final_answer'][:250]}")
        results["experiments"].append({"name": "production_run", "result": result})

    # ---- Naive vs Production comparison ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Naive vs Production Pipeline")
    print("=" * 60)

    comparison_queries = [
        "how does that thing work?",
        "How do vector search and reranking work together?",
    ]

    for query in comparison_queries:
        # Naive
        naive_retrieved = search_documents(query, DOCUMENTS, top_k=3)
        naive_context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in naive_retrieved)
        naive_response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system=f"Answer based on this context.\n\nContext:\n{naive_context}"
        )
        naive_answer = naive_response.content[0].text

        # Production
        prod_result = production_rag_pipeline(client, query, DOCUMENTS)

        print(f"\n  Query: '{query}'")
        print(f"\n  NAIVE:")
        print(f"    Retrieved: {[r['title'] for r in naive_retrieved]}")
        print(f"    Answer: {naive_answer[:200]}")
        print(f"\n  PRODUCTION:")
        print(f"    Retrieved: {prod_result['final_sources']}")
        print(f"    Answer: {prod_result['final_answer'][:200]}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Production Pipeline Architecture")
    print("=" * 60)

    print("""
THE PRODUCTION PIPELINE:

  Query
    |
    v
  [Stage 1] Query Rewriting
    |  "how does that thing work?" -> "How does transformer self-attention work?"
    v
  [Stage 2] Hybrid Search
    |  BM25 (keywords) + Vector (semantics) in parallel
    v
  [Stage 3] RRF Fusion
    |  Merge rankings without score normalization
    v
  [Stage 4] Cross-Encoder Reranking
    |  LLM scores (query, doc) pairs for true relevance
    v
  [Stage 5] Answer Generation
    |  Cite sources, stay grounded in context
    v
  Final Answer

EACH STAGE ADDRESSES A SPECIFIC FAILURE:
  1. Rewriting:  vague queries -> specific queries
  2. Hybrid:     keyword misses -> BM25 catches them
  3. RRF:        score normalization issues -> rank-based fusion
  4. Reranking:  false positives -> LLM filters them out
  5. Citation:   ungrounded claims -> source attribution

--> Next: Run rag_eval.py to evaluate pipeline quality
""")

    results["summary"] = {
        "strategy": "production_multi_stage_rag",
        "stages": ["query_rewriting", "hybrid_search", "rrf_fusion",
                    "cross_encoder_reranking", "cited_generation"],
        "key_insight": "Each pipeline stage fixes a specific failure mode",
    }

    results_path = Path(__file__).parent / "results" / "production_pipeline_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_production_pipeline()
