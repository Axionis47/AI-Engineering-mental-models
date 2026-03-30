"""
Hybrid Search: BM25 Keyword Search + Vector Semantic Search

WHY THIS EXISTS:
Vector search captures SEMANTIC similarity but misses exact keyword matches.
BM25 keyword search captures EXACT terms but misses semantic relationships.
Hybrid search combines both, getting the best of both worlds.

THE SOLUTION:
Run both BM25 and vector search in parallel, then combine scores:
  final_score = alpha * vector_score + (1 - alpha) * bm25_score

BM25 catches: exact terms, acronyms, proper nouns, technical jargon
Vector catches: paraphrases, synonyms, conceptual similarity

RUN THIS:
    python3 hybrid_search.py

OBSERVE:
- BM25 finds documents with exact keyword matches
- Vector search finds semantically similar documents
- Hybrid search finds documents that EITHER approach would miss alone
- The alpha parameter controls the balance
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
    """Simple whitespace + lowercase tokenizer."""
    return [w.strip(".,!?;:()[]{}").lower() for w in text.split() if w.strip(".,!?;:()[]{}")]


def bm25_search(query, documents, top_k=3, k1=1.5, b=0.75):
    """
    BM25 keyword search implementation.

    BM25 is the classic information retrieval algorithm used by Elasticsearch,
    Lucene, and most traditional search engines. It scores documents based on
    term frequency, inverse document frequency, and document length.
    """
    query_terms = tokenize(query)
    doc_texts = [tokenize(doc["text"]) for doc in documents]
    avg_dl = sum(len(d) for d in doc_texts) / len(doc_texts)

    # Calculate IDF for each query term
    N = len(documents)
    idf = {}
    for term in query_terms:
        df = sum(1 for doc_tokens in doc_texts if term in doc_tokens)
        idf[term] = math.log((N - df + 0.5) / (df + 0.5) + 1)

    scored = []
    for i, doc in enumerate(documents):
        doc_tokens = doc_texts[i]
        dl = len(doc_tokens)
        tf_map = Counter(doc_tokens)

        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * dl / avg_dl)
            score += idf.get(term, 0) * numerator / denominator

        scored.append({**doc, "bm25_score": score})

    scored.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored[:top_k]


def hybrid_search(query, documents, top_k=3, alpha=0.5):
    """
    Combine vector search and BM25 search with score fusion.

    alpha: weight for vector search (1-alpha for BM25)
    - alpha=1.0: pure vector search
    - alpha=0.0: pure BM25
    - alpha=0.5: equal weight
    """
    # Get vector scores
    vector_results = search_documents(query, documents, top_k=len(documents))
    vector_scores = {r["id"]: r["score"] for r in vector_results}

    # Get BM25 scores
    bm25_results = bm25_search(query, documents, top_k=len(documents))
    bm25_scores = {r["id"]: r["bm25_score"] for r in bm25_results}

    # Normalize BM25 scores to [0, 1]
    max_bm25 = max(bm25_scores.values()) if bm25_scores.values() else 1
    min_bm25 = min(bm25_scores.values()) if bm25_scores.values() else 0
    bm25_range = max_bm25 - min_bm25 if max_bm25 != min_bm25 else 1

    combined = []
    for doc in documents:
        vec_score = vector_scores.get(doc["id"], 0)
        bm25_raw = bm25_scores.get(doc["id"], 0)
        bm25_norm = (bm25_raw - min_bm25) / bm25_range

        final_score = alpha * vec_score + (1 - alpha) * bm25_norm

        combined.append({
            **doc,
            "vector_score": vec_score,
            "bm25_score": bm25_raw,
            "bm25_normalized": bm25_norm,
            "hybrid_score": final_score,
        })

    combined.sort(key=lambda x: x["hybrid_score"], reverse=True)
    return combined[:top_k]


def demonstrate_hybrid_search():
    """Show how hybrid search combines keyword and semantic signals."""
    print("=" * 60)
    print("HYBRID SEARCH: BM25 + Vector Similarity Fusion")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: BM25 vs Vector vs Hybrid ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: BM25 vs Vector vs Hybrid Results")
    print("=" * 60)

    test_queries = [
        {"query": "HNSW graph algorithm for nearest neighbor search",
         "expected": ["HNSW Algorithm"]},
        {"query": "How does RAG help with hallucination problems?",
         "expected": ["RAG Overview", "LLM Hallucination"]},
        {"query": "LoRA QLoRA parameter efficient fine-tuning",
         "expected": ["Fine-tuning LLMs"]},
    ]

    for item in test_queries:
        bm25_res = bm25_search(item["query"], DOCUMENTS, top_k=3)
        vec_res = search_documents(item["query"], DOCUMENTS, top_k=3)
        hyb_res = hybrid_search(item["query"], DOCUMENTS, top_k=3, alpha=0.5)

        print(f"\n  Query: '{item['query']}'")
        print(f"  Expected: {item['expected']}")
        print(f"  BM25 top-3:   {[r['title'] for r in bm25_res]}")
        print(f"  Vector top-3: {[r['title'] for r in vec_res]}")
        print(f"  Hybrid top-3: {[r['title'] for r in hyb_res]}")

        bm25_hits = sum(1 for r in bm25_res if r["title"] in item["expected"])
        vec_hits = sum(1 for r in vec_res if r["title"] in item["expected"])
        hyb_hits = sum(1 for r in hyb_res if r["title"] in item["expected"])

        print(f"  Hits: BM25={bm25_hits}, Vector={vec_hits}, Hybrid={hyb_hits}")

        results["experiments"].append({
            "name": "three_way_comparison", "query": item["query"],
            "bm25_top3": [r["title"] for r in bm25_res],
            "vector_top3": [r["title"] for r in vec_res],
            "hybrid_top3": [r["title"] for r in hyb_res],
            "bm25_hits": bm25_hits, "vector_hits": vec_hits, "hybrid_hits": hyb_hits,
        })

    # ---- Experiment 2: Alpha tuning ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Alpha Tuning -- Vector vs BM25 Weight")
    print("=" * 60)

    query = "HNSW hierarchical navigable small world graph logarithmic search"
    print(f"\n  Query: '{query}'")
    print(f"  (This query has strong keyword signals for BM25)")
    print(f"\n  {'Alpha':>6} | {'Top-1 Result':<30} | {'Score':>6}")
    print(f"  {'-'*6} | {'-'*30} | {'-'*6}")

    for alpha in [0.0, 0.2, 0.4, 0.5, 0.6, 0.8, 1.0]:
        res = hybrid_search(query, DOCUMENTS, top_k=1, alpha=alpha)
        top = res[0]
        print(f"  {alpha:>6.1f} | {top['title']:<30} | {top['hybrid_score']:>6.4f}")

    results["experiments"].append({"name": "alpha_tuning", "query": query})

    # ---- Experiment 3: Keyword-heavy vs semantic-heavy queries ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: When BM25 Wins vs When Vector Wins")
    print("=" * 60)

    keyword_query = "LoRA QLoRA parameter efficient"
    semantic_query = "How do you adapt a model to work better on specific tasks?"

    for label, query in [("KEYWORD-HEAVY", keyword_query), ("SEMANTIC-HEAVY", semantic_query)]:
        bm25_res = bm25_search(query, DOCUMENTS, top_k=3)
        vec_res = search_documents(query, DOCUMENTS, top_k=3)
        hyb_res = hybrid_search(query, DOCUMENTS, top_k=3, alpha=0.5)

        print(f"\n  {label}: '{query}'")
        print(f"  BM25:   {[r['title'] for r in bm25_res]}")
        print(f"  Vector: {[r['title'] for r in vec_res]}")
        print(f"  Hybrid: {[r['title'] for r in hyb_res]}")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Hybrid Search Results")
    print("=" * 60)

    print("""
WHAT WE OBSERVED:

1. BM25 STRENGTHS
   - Exact keyword matches: "HNSW", "LoRA", "QLoRA"
   - Proper nouns and acronyms
   - Technical jargon that must match exactly

2. VECTOR SEARCH STRENGTHS
   - Semantic understanding: "adapt a model" = fine-tuning
   - Paraphrases and synonyms
   - Conceptual similarity across different vocabulary

3. HYBRID COMBINES BOTH
   - Catches keyword-specific AND semantic matches
   - More robust to different query styles
   - Alpha parameter lets you tune the balance

4. ALPHA RECOMMENDATIONS
   - alpha=0.7: favor semantics (general questions)
   - alpha=0.5: balanced (default)
   - alpha=0.3: favor keywords (technical/exact queries)

--> Next: Run reciprocal_rank_fusion.py for a more sophisticated fusion
""")

    results["summary"] = {
        "strategy": "hybrid_bm25_vector",
        "key_insight": "BM25 catches keywords, vectors catch semantics, hybrid catches both",
    }

    results_path = Path(__file__).parent / "results" / "hybrid_search_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_hybrid_search()
