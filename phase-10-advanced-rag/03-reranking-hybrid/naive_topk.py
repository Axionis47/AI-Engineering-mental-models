"""
Naive Top-K: Cosine Similarity Ranking and Its False Positive Problem

WHY THIS EXISTS:
The simplest retrieval strategy is cosine similarity top-k: embed the query,
compare against all document embeddings, return the k highest-scoring docs.
This WORKS, but has a critical flaw: it treats all high-scoring documents
as equally relevant, even when several are false positives.

THE PROBLEM:
Cosine similarity is a crude relevance signal. Two documents can have similar
embeddings for different reasons (shared vocabulary, similar structure) without
being relevant to the query. Top-k returns these false positives alongside
truly relevant documents, polluting the LLM context.

RUN THIS:
    python3 naive_topk.py

OBSERVE:
- Some top-k results are clearly irrelevant (false positives)
- Score differences between relevant and irrelevant docs are tiny
- The LLM gets confused by mixed-quality context
- We need a second-stage filter: reranking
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


def demonstrate_naive_topk():
    """Show the false positive problem with naive top-k retrieval."""
    print("=" * 60)
    print("NAIVE TOP-K: Cosine Similarity and False Positives")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: False positives in top-k ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: False Positives in Top-K Results")
    print("=" * 60)

    test_queries = [
        {"query": "How does RAG reduce hallucination in language models?",
         "relevant": ["RAG Overview", "LLM Hallucination"],
         "irrelevant_ok": ["Transformer Architecture", "Vector Search"]},
        {"query": "What algorithms make vector search fast?",
         "relevant": ["HNSW Algorithm", "Vector Search"],
         "irrelevant_ok": ["Embedding Models"]},
        {"query": "How do you adapt a pre-trained model to a new domain?",
         "relevant": ["Fine-tuning LLMs"],
         "irrelevant_ok": ["Prompt Engineering"]},
    ]

    fp_results = []
    for item in test_queries:
        all_results = search_documents(item["query"], DOCUMENTS, top_k=5)

        print(f"\n  Query: '{item['query']}'")
        print(f"  Relevant docs: {item['relevant']}")
        print(f"  Top-5 results:")

        false_positives = 0
        for i, r in enumerate(all_results):
            is_relevant = r["title"] in item["relevant"]
            marker = "RELEVANT" if is_relevant else "FALSE POSITIVE"
            if not is_relevant:
                false_positives += 1
            print(f"    {i+1}. [{marker}] '{r['title']}' (score: {r['score']:.4f})")

        print(f"  False positives in top-5: {false_positives}")

        fp_results.append({
            "query": item["query"],
            "relevant": item["relevant"],
            "top_5": [{"title": r["title"], "score": round(r["score"], 4),
                       "is_relevant": r["title"] in item["relevant"]} for r in all_results],
            "false_positives": false_positives,
        })
    results["experiments"].append({"name": "false_positives", "tests": fp_results})

    # ---- Experiment 2: Score clustering problem ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Score Clustering -- Why Top-K Misleads")
    print("=" * 60)

    query = "How does cross-encoder reranking improve retrieval accuracy?"
    all_results = search_documents(query, DOCUMENTS, top_k=len(DOCUMENTS))
    scores = [r["score"] for r in all_results]

    print(f"\n  Query: '{query}'")
    print(f"  Score distribution:")
    for r in all_results:
        bar_len = int((r["score"] - min(scores)) / (max(scores) - min(scores) + 0.001) * 30)
        is_relevant = r["title"] == "Cross-Encoder Reranking"
        marker = " <<<" if is_relevant else ""
        print(f"    {r['score']:.4f} {'#' * bar_len} {r['title']}{marker}")

    score_spread = max(scores) - min(scores)
    top_3_spread = scores[0] - scores[2]
    print(f"\n  Total spread: {score_spread:.4f}")
    print(f"  Top-3 spread: {top_3_spread:.4f}")
    if top_3_spread < 0.05:
        print(f"  WARNING: Top-3 scores too close -- top-k cannot distinguish relevant from irrelevant!")

    results["experiments"].append({
        "name": "score_clustering", "query": query,
        "scores": [{"title": r["title"], "score": round(r["score"], 4)} for r in all_results],
        "total_spread": round(score_spread, 4), "top_3_spread": round(top_3_spread, 4),
    })

    # ---- Experiment 3: Impact on LLM answers ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: How False Positives Degrade LLM Answers")
    print("=" * 60)

    query = "What is cross-encoder reranking and how does it improve search?"

    top_3 = search_documents(query, DOCUMENTS, top_k=3)
    top_3_titles = [r["title"] for r in top_3]
    relevant_in_top3 = sum(1 for r in top_3 if r["title"] == "Cross-Encoder Reranking")

    context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in top_3)
    response = client.messages.create(
        model="llama3.2", max_tokens=300,
        messages=[{"role": "user", "content": query}],
        system=f"Answer based ONLY on this context.\n\nContext:\n{context}"
    )
    answer = response.content[0].text

    print(f"\n  Query: '{query}'")
    print(f"  Top-3 retrieved: {top_3_titles}")
    print(f"  Relevant docs in top-3: {relevant_in_top3}")
    print(f"  Answer: {answer[:300]}")

    if relevant_in_top3 == 0:
        print(f"\n  PROBLEM: The relevant document was NOT in the top-3!")
        print(f"  The LLM had to answer from irrelevant context.")

    results["experiments"].append({
        "name": "answer_degradation", "query": query,
        "top_3": top_3_titles, "relevant_in_top3": relevant_in_top3,
        "answer": answer,
    })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Why Naive Top-K Is Not Enough")
    print("=" * 60)

    total_fp = sum(r["false_positives"] for r in fp_results)
    total_results = len(fp_results) * 5

    print(f"""
WHAT WE OBSERVED:

1. FALSE POSITIVES ARE COMMON
   - {total_fp} false positives in {total_results} total top-5 results
   - Cosine similarity catches surface-level similarity, not true relevance
   - Documents with shared vocabulary score high even when irrelevant

2. SCORES CLUSTER TOGETHER
   - Top-k scores are often within 0.01-0.05 of each other
   - No clear "relevant vs irrelevant" boundary
   - Choosing top-3 vs top-5 is arbitrary when scores are this close

3. LLM ANSWERS DEGRADE
   - False positives dilute the relevant context
   - The LLM tries to use ALL provided context, including irrelevant docs
   - Answer quality drops when the relevant doc is surrounded by noise

THE CORE PROBLEM:
Bi-encoder similarity (embed query and doc separately, compare) is FAST
but IMPRECISE. It cannot capture fine-grained query-document interactions.

THE FIX: Cross-encoder reranking -- score (query, document) pairs JOINTLY.

--> Next: Run cross_encoder_rerank.py to see the improvement
""")

    results["summary"] = {
        "strategy": "naive_cosine_topk",
        "false_positive_rate": f"{total_fp}/{total_results}",
        "key_insight": "Cosine similarity is fast but imprecise -- reranking is needed",
    }

    results_path = Path(__file__).parent / "results" / "naive_topk_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_naive_topk()
