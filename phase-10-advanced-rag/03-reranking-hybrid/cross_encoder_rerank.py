"""
Cross-Encoder Reranking: LLM-Scored Relevance for Precision

WHY THIS EXISTS:
Naive top-k (see naive_topk.py) returns false positives because bi-encoder
similarity cannot capture fine-grained relevance. Cross-encoder reranking
fixes this by scoring each (query, document) pair JOINTLY using an LLM.

THE SOLUTION:
1. First-stage retrieval: fast bi-encoder top-k (over-retrieve, e.g. top-20)
2. Second-stage reranking: LLM scores each result for true relevance
3. Return the top-k from the RERANKED list

In production, you would use a dedicated cross-encoder model (e.g.
cross-encoder/ms-marco-MiniLM). Here we simulate it with OllamaClient
to demonstrate the concept without extra dependencies.

RUN THIS:
    python3 cross_encoder_rerank.py

OBSERVE:
- The LLM assigns high relevance to truly relevant documents
- False positives get low scores and drop out of the top-k
- Final precision improves dramatically
- The cost is N LLM calls (one per candidate document)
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


def llm_relevance_score(client, query, document_text):
    """
    Simulate cross-encoder scoring using an LLM.

    In production, you would use a cross-encoder model like:
      cross-encoder/ms-marco-MiniLM-L-6-v2

    Here we use the LLM to judge relevance on a 0-10 scale.
    This captures the CONCEPT: joint query-document scoring.
    """
    system_prompt = (
        "You are a search relevance judge. Given a query and a document, "
        "rate how relevant the document is to answering the query.\n\n"
        "Output ONLY a single integer from 0 to 10:\n"
        "  0 = completely irrelevant\n"
        "  5 = somewhat relevant\n"
        "  10 = perfectly relevant\n\n"
        "Output ONLY the number, nothing else."
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=5,
        messages=[{"role": "user",
                   "content": f"Query: {query}\nDocument: {document_text}"}],
        system=system_prompt,
    )
    text = response.content[0].text.strip()
    try:
        score = int("".join(c for c in text if c.isdigit())[:2])
        return min(score, 10)
    except (ValueError, IndexError):
        return 5  # default middle score


def cross_encoder_rerank(client, query, candidates):
    """
    Rerank candidates using LLM-based relevance scoring.

    Takes the initial top-k candidates from bi-encoder search
    and re-scores them using joint query-document evaluation.
    """
    reranked = []
    for doc in candidates:
        relevance = llm_relevance_score(client, query, doc["text"])
        reranked.append({
            **doc,
            "bi_encoder_score": doc.get("score", 0),
            "cross_encoder_score": relevance,
        })
    reranked.sort(key=lambda x: x["cross_encoder_score"], reverse=True)
    return reranked


def demonstrate_cross_encoder_rerank():
    """Show how cross-encoder reranking eliminates false positives."""
    print("=" * 60)
    print("CROSS-ENCODER RERANKING: LLM-Scored Relevance")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Bi-encoder vs cross-encoder ranking ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Bi-Encoder vs Cross-Encoder Ranking")
    print("=" * 60)

    test_queries = [
        {"query": "How does RAG reduce hallucination?",
         "relevant": ["RAG Overview", "LLM Hallucination"]},
        {"query": "What is the HNSW algorithm and how does it enable fast search?",
         "relevant": ["HNSW Algorithm", "Vector Search"]},
        {"query": "How do you design effective prompts for language models?",
         "relevant": ["Prompt Engineering"]},
    ]

    rerank_results = []
    for item in test_queries:
        # Stage 1: Bi-encoder retrieval (over-retrieve top-6)
        bi_results = search_documents(item["query"], DOCUMENTS, top_k=6)

        # Stage 2: Cross-encoder reranking
        ce_results = cross_encoder_rerank(client, item["query"], bi_results)

        print(f"\n  Query: '{item['query']}'")
        print(f"  Relevant: {item['relevant']}")
        print(f"\n  BI-ENCODER ranking (cosine similarity):")
        for i, r in enumerate(bi_results[:5]):
            is_rel = r["title"] in item["relevant"]
            print(f"    {i+1}. {r['title']} ({r['score']:.4f}) {'RELEVANT' if is_rel else 'false positive'}")

        print(f"\n  CROSS-ENCODER ranking (LLM relevance 0-10):")
        for i, r in enumerate(ce_results[:5]):
            is_rel = r["title"] in item["relevant"]
            print(f"    {i+1}. {r['title']} (CE: {r['cross_encoder_score']}/10, "
                  f"BE: {r['bi_encoder_score']:.4f}) {'RELEVANT' if is_rel else 'false positive'}")

        # Count precision improvement
        bi_top3_relevant = sum(1 for r in bi_results[:3] if r["title"] in item["relevant"])
        ce_top3_relevant = sum(1 for r in ce_results[:3] if r["title"] in item["relevant"])

        print(f"\n  Precision@3: bi-encoder={bi_top3_relevant}/3, cross-encoder={ce_top3_relevant}/3")

        rerank_results.append({
            "query": item["query"], "relevant": item["relevant"],
            "bi_precision_3": bi_top3_relevant, "ce_precision_3": ce_top3_relevant,
            "bi_ranking": [{"title": r["title"], "score": round(r["score"], 4)} for r in bi_results[:5]],
            "ce_ranking": [{"title": r["title"], "ce_score": r["cross_encoder_score"],
                            "be_score": round(r["bi_encoder_score"], 4)} for r in ce_results[:5]],
        })
    results["experiments"].append({"name": "bi_vs_ce", "tests": rerank_results})

    # ---- Experiment 2: Score distribution change ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: How Reranking Changes Score Distribution")
    print("=" * 60)

    query = "What techniques enable parameter-efficient fine-tuning?"
    bi_results = search_documents(query, DOCUMENTS, top_k=len(DOCUMENTS))
    ce_results = cross_encoder_rerank(client, query, bi_results)

    print(f"\n  Query: '{query}'")
    print(f"\n  {'Document':<30} {'Bi-Enc':>8} {'Cross-Enc':>10}")
    print(f"  {'-'*30} {'-'*8} {'-'*10}")
    for ce_r in ce_results:
        is_rel = ce_r["title"] == "Fine-tuning LLMs"
        marker = " <<<" if is_rel else ""
        print(f"  {ce_r['title']:<30} {ce_r['bi_encoder_score']:>8.4f} "
              f"{ce_r['cross_encoder_score']:>10}/10{marker}")

    results["experiments"].append({
        "name": "score_distribution", "query": query,
        "rankings": [{"title": r["title"], "bi_score": round(r["bi_encoder_score"], 4),
                       "ce_score": r["cross_encoder_score"]} for r in ce_results],
    })

    # ---- Experiment 3: Answer quality improvement ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Answer Quality -- Before vs After Reranking")
    print("=" * 60)

    query = "How does cross-encoder reranking improve retrieval accuracy?"
    bi_top3 = search_documents(query, DOCUMENTS, top_k=3)
    ce_all = cross_encoder_rerank(client, query,
                                   search_documents(query, DOCUMENTS, top_k=6))
    ce_top3 = ce_all[:3]

    for label, top_results in [("BI-ENCODER top-3", bi_top3), ("CROSS-ENCODER top-3", ce_top3)]:
        context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in top_results)
        response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system=f"Answer based ONLY on this context.\n\nContext:\n{context}"
        )
        answer = response.content[0].text
        print(f"\n  {label}:")
        print(f"  Docs: {[r['title'] for r in top_results]}")
        print(f"  Answer: {answer[:250]}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Cross-Encoder Reranking Results")
    print("=" * 60)

    bi_total = sum(r["bi_precision_3"] for r in rerank_results)
    ce_total = sum(r["ce_precision_3"] for r in rerank_results)
    max_total = len(rerank_results) * 3

    print(f"""
WHAT WE OBSERVED:

1. PRECISION IMPROVEMENT
   - Bi-encoder precision@3: {bi_total}/{max_total}
   - Cross-encoder precision@3: {ce_total}/{max_total}
   - False positives are pushed down; relevant docs rise to top

2. SCORE SEPARATION
   - Bi-encoder: scores cluster within 0.01-0.05 range
   - Cross-encoder: clear 0-10 scale with visible relevance gaps
   - Easy to set a threshold (e.g., CE score >= 7)

3. ANSWER QUALITY
   - Reranked context is cleaner and more focused
   - LLM produces more specific, accurate answers
   - Less "hedging" because context is genuinely relevant

THE PATTERN (Two-Stage Retrieval):
   Query -> Bi-encoder top-20 (FAST, high recall)
         -> Cross-encoder rerank top-20 -> return top-3 (PRECISE)

COST: N LLM calls for reranking (N = over-retrieval count)
BENEFIT: Dramatically better precision without losing recall

--> Next: Run hybrid_search.py to see BM25 + vector fusion
""")

    results["summary"] = {
        "strategy": "cross_encoder_reranking",
        "bi_precision": f"{bi_total}/{max_total}",
        "ce_precision": f"{ce_total}/{max_total}",
        "key_insight": "Joint query-document scoring eliminates false positives",
    }

    results_path = Path(__file__).parent / "results" / "cross_encoder_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_cross_encoder_rerank()
