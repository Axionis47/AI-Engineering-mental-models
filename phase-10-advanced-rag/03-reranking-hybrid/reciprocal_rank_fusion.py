"""
Reciprocal Rank Fusion: Combining Multiple Retrieval Signals

WHY THIS EXISTS:
Hybrid search (see hybrid_search.py) combines BM25 and vector scores using
a weighted sum. But this requires score normalization and alpha tuning.
Reciprocal Rank Fusion (RRF) is a simpler, more robust alternative that
combines RANKINGS instead of scores.

THE SOLUTION:
For each document, compute: RRF_score = sum(1 / (k + rank_i))
where rank_i is the document's rank in retrieval system i, and k is a
constant (typically 60). This is parameter-free and works across any
number of retrieval systems with different score distributions.

RUN THIS:
    python3 reciprocal_rank_fusion.py

OBSERVE:
- RRF does not require score normalization
- Documents ranked highly by MULTIPLE systems rise to the top
- Works with any number of retrieval signals
- More robust than weighted score fusion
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
        score = 0.0
        for term in query_terms:
            tf = tf_map.get(term, 0)
            score += idf.get(term, 0) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl / avg_dl))
        scored.append({**doc, "bm25_score": score})
    scored.sort(key=lambda x: x["bm25_score"], reverse=True)
    return scored[:top_k]


def reciprocal_rank_fusion(*rankings, k=60):
    """
    Combine multiple ranked lists using Reciprocal Rank Fusion.

    For each document, the RRF score is:
        RRF(d) = sum over all rankings R of: 1 / (k + rank_R(d))

    k is a smoothing constant (default 60, from the original paper).
    Documents ranked highly by multiple systems get the highest RRF scores.
    """
    doc_scores = {}
    doc_data = {}

    for ranking in rankings:
        for rank, doc in enumerate(ranking):
            doc_id = doc["id"]
            rrf_contribution = 1.0 / (k + rank + 1)  # rank is 0-indexed
            doc_scores[doc_id] = doc_scores.get(doc_id, 0) + rrf_contribution
            if doc_id not in doc_data:
                doc_data[doc_id] = doc

    fused = []
    for doc_id, rrf_score in doc_scores.items():
        fused.append({**doc_data[doc_id], "rrf_score": rrf_score})

    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused


def demonstrate_rrf():
    """Show how Reciprocal Rank Fusion combines retrieval signals."""
    print("=" * 60)
    print("RECIPROCAL RANK FUSION: Combining Multiple Rankings")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: RRF vs individual rankings ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: BM25 Ranking vs Vector Ranking vs RRF")
    print("=" * 60)

    test_queries = [
        {"query": "How does HNSW enable fast approximate nearest neighbor search?",
         "expected": ["HNSW Algorithm", "Vector Search"]},
        {"query": "RAG reduces hallucination by grounding in documents",
         "expected": ["RAG Overview", "LLM Hallucination"]},
        {"query": "LoRA parameter efficient fine-tuning adapts models",
         "expected": ["Fine-tuning LLMs"]},
    ]

    rrf_results = []
    for item in test_queries:
        bm25_ranking = bm25_search(item["query"], DOCUMENTS, top_k=len(DOCUMENTS))
        vec_ranking = search_documents(item["query"], DOCUMENTS, top_k=len(DOCUMENTS))
        fused = reciprocal_rank_fusion(bm25_ranking, vec_ranking, k=60)

        print(f"\n  Query: '{item['query']}'")
        print(f"  Expected: {item['expected']}")

        print(f"\n  {'Rank':<5} {'BM25':<28} {'Vector':<28} {'RRF':<28}")
        print(f"  {'-'*5} {'-'*28} {'-'*28} {'-'*28}")
        for rank in range(min(5, len(DOCUMENTS))):
            bm25_title = bm25_ranking[rank]["title"] if rank < len(bm25_ranking) else "-"
            vec_title = vec_ranking[rank]["title"] if rank < len(vec_ranking) else "-"
            rrf_title = fused[rank]["title"] if rank < len(fused) else "-"
            rrf_score = fused[rank]["rrf_score"] if rank < len(fused) else 0
            print(f"  {rank+1:<5} {bm25_title:<28} {vec_title:<28} {rrf_title:<22} ({rrf_score:.4f})")

        rrf_top3 = [r["title"] for r in fused[:3]]
        hits = sum(1 for t in rrf_top3 if t in item["expected"])
        print(f"\n  RRF top-3 hits: {hits}/{len(item['expected'])}")

        rrf_results.append({
            "query": item["query"], "expected": item["expected"],
            "rrf_top3": rrf_top3, "hits": hits,
        })
    results["experiments"].append({"name": "rrf_comparison", "tests": rrf_results})

    # ---- Experiment 2: RRF with 3 signals ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: RRF With Three Retrieval Signals")
    print("=" * 60)

    query = "How do embedding models capture semantic meaning for search?"

    # Three different retrieval approaches
    vec_ranking = search_documents(query, DOCUMENTS, top_k=len(DOCUMENTS))
    bm25_ranking = bm25_search(query, DOCUMENTS, top_k=len(DOCUMENTS))

    # Third signal: title-based search
    title_query_vec = simple_embed(query)
    title_ranking = []
    for doc in DOCUMENTS:
        title_vec = simple_embed(doc["title"])
        score = cosine_similarity(title_query_vec, title_vec)
        title_ranking.append({**doc, "title_score": score})
    title_ranking.sort(key=lambda x: x["title_score"], reverse=True)

    # Fuse all three
    fused_2 = reciprocal_rank_fusion(vec_ranking, bm25_ranking, k=60)
    fused_3 = reciprocal_rank_fusion(vec_ranking, bm25_ranking, title_ranking, k=60)

    print(f"\n  Query: '{query}'")
    print(f"\n  2-signal RRF top-3: {[r['title'] for r in fused_2[:3]]}")
    print(f"  3-signal RRF top-3: {[r['title'] for r in fused_3[:3]]}")
    print(f"\n  Adding more signals improves robustness -- documents must rank")
    print(f"  well across MULTIPLE approaches to reach the top.")

    results["experiments"].append({
        "name": "three_signal_rrf", "query": query,
        "rrf_2_top3": [r["title"] for r in fused_2[:3]],
        "rrf_3_top3": [r["title"] for r in fused_3[:3]],
    })

    # ---- Experiment 3: RRF k parameter sensitivity ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: RRF k Parameter Sensitivity")
    print("=" * 60)

    query = "Vector database cosine similarity nearest neighbor"
    bm25_r = bm25_search(query, DOCUMENTS, top_k=len(DOCUMENTS))
    vec_r = search_documents(query, DOCUMENTS, top_k=len(DOCUMENTS))

    print(f"\n  Query: '{query}'")
    print(f"  {'k':>5} | Top-3 RRF results")
    print(f"  {'-'*5} | {'-'*50}")
    for k_val in [1, 10, 30, 60, 100]:
        fused = reciprocal_rank_fusion(bm25_r, vec_r, k=k_val)
        top3 = [r["title"] for r in fused[:3]]
        print(f"  {k_val:>5} | {top3}")

    print(f"\n  k=60 (default) works well in most cases.")
    print(f"  Lower k gives more weight to top-ranked documents.")
    print(f"  Higher k smooths differences between ranks.")

    # ---- Experiment 4: Answer quality ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Answer Quality With RRF-Fused Context")
    print("=" * 60)

    query = "Explain how RAG systems use vector databases and embeddings to retrieve relevant documents"
    vec_r = search_documents(query, DOCUMENTS, top_k=len(DOCUMENTS))
    bm25_r = bm25_search(query, DOCUMENTS, top_k=len(DOCUMENTS))
    fused = reciprocal_rank_fusion(vec_r, bm25_r, k=60)

    for label, top_results in [("VECTOR-ONLY", vec_r[:3]), ("RRF-FUSED", fused[:3])]:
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
    print("ANALYSIS: Reciprocal Rank Fusion Results")
    print("=" * 60)

    print("""
WHAT WE OBSERVED:

1. RRF IS PARAMETER-FREE
   - No alpha tuning needed (unlike weighted score fusion)
   - No score normalization required
   - k=60 works well as default

2. CONSENSUS RANKING
   - Documents ranked highly by MULTIPLE systems rise to the top
   - A doc at rank 1 in BM25 and rank 5 in vector beats
     a doc at rank 1 in vector but rank 20 in BM25

3. EXTENSIBLE
   - Easy to add more retrieval signals (title search, metadata, etc.)
   - Each additional signal improves robustness
   - No reweighting needed when adding signals

4. RRF vs WEIGHTED FUSION
   - RRF: simpler, no tuning, works across score distributions
   - Weighted fusion: more control, but requires normalization
   - In practice, RRF performs comparably with much less effort

--> This completes Module 3. See results/ranking_analysis.md
--> Then continue to ../04-recursive-retrieval/single_pass.py
""")

    results["summary"] = {
        "strategy": "reciprocal_rank_fusion",
        "key_insight": "Rank-based fusion is simpler and more robust than score fusion",
    }

    results_path = Path(__file__).parent / "results" / "rrf_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_rrf()
