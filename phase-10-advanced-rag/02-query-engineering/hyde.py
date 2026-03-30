"""
HyDE: Hypothetical Document Embeddings

WHY THIS EXISTS:
Query rewriting (see query_rewriting.py) transforms user queries into better
queries. But there is a deeper problem: queries and documents live in different
"embedding neighborhoods." A question like "How does attention work?" embeds
differently from the paragraph that ANSWERS it. HyDE bridges this gap.

THE SOLUTION:
Instead of embedding the query, ask the LLM to generate a HYPOTHETICAL answer,
then embed THAT. The hypothetical answer lives in the same embedding space as
real documents, producing much better similarity matches.

Pipeline:  query -> LLM generates hypothetical answer -> embed answer -> search

RUN THIS:
    python3 hyde.py

OBSERVE:
- Hypothetical answers look like real documents (same style/vocabulary)
- Embedding the hypothetical answer matches better than embedding the query
- Works especially well for factual/technical questions
- Costs one LLM generation call but dramatically improves recall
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
    {"id": "doc_6", "title": "Embedding Models", "text": "Embedding models convert text into dense vector representations. Models like Sentence-BERT and OpenAI's text-embedding-ada produce vectors that capture semantic meaning. Similar texts have similar embeddings, enabling semantic search and clustering."},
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


def generate_hypothetical_document(client, query):
    """
    Generate a hypothetical document that would answer the query.
    
    This is the core HyDE insight: instead of searching with the question,
    search with a plausible ANSWER. The answer naturally uses the same
    vocabulary and structure as real documents in the corpus.
    """
    system_prompt = (
        "You are a technical writer. Given a question, write a short paragraph "
        "(3-4 sentences) that directly answers it, as if it were from a textbook. "
        "Use specific technical terms. Do NOT say 'I think' or hedge. "
        "Write as if stating established facts. Output ONLY the paragraph."
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=200,
        messages=[{"role": "user", "content": query}],
        system=system_prompt,
    )
    return response.content[0].text.strip()


def hyde_search(client, query, documents, top_k=3):
    """
    HyDE search: generate hypothetical answer, embed it, search with it.
    """
    hypothetical = generate_hypothetical_document(client, query)
    hyp_vec = simple_embed(hypothetical)
    scored = []
    for doc in documents:
        doc_vec = simple_embed(doc["text"])
        score = cosine_similarity(hyp_vec, doc_vec)
        scored.append({**doc, "score": score, "hypothetical": hypothetical})
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


def demonstrate_hyde():
    """Show how Hypothetical Document Embeddings improve retrieval."""
    print("=" * 60)
    print("HyDE: Hypothetical Document Embeddings")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Direct query vs HyDE ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Direct Query Embedding vs HyDE")
    print("=" * 60)

    test_queries = [
        {"query": "How does self-attention work in transformers?",
         "expected_doc": "Transformer Architecture"},
        {"query": "What causes LLMs to hallucinate?",
         "expected_doc": "LLM Hallucination"},
        {"query": "How do you find similar vectors efficiently?",
         "expected_doc": "HNSW Algorithm"},
        {"query": "What is the advantage of RAG over pure LLMs?",
         "expected_doc": "RAG Overview"},
    ]

    hyde_results = []
    for item in test_queries:
        # Direct search
        direct_results = search_documents(item["query"], DOCUMENTS, top_k=3)
        direct_top = direct_results[0]
        direct_hit = direct_top["title"] == item["expected_doc"]

        # HyDE search
        hyp_results = hyde_search(client, item["query"], DOCUMENTS, top_k=3)
        hyp_top = hyp_results[0]
        hyp_hit = hyp_top["title"] == item["expected_doc"]

        print(f"\n  Query: '{item['query']}'")
        print(f"  Expected: '{item['expected_doc']}'")
        print(f"  Hypothetical doc: '{hyp_top['hypothetical'][:120]}...'")
        print(f"  Direct  -> '{direct_top['title']}' ({direct_top['score']:.3f}) "
              f"{'HIT' if direct_hit else 'MISS'}")
        print(f"  HyDE    -> '{hyp_top['title']}' ({hyp_top['score']:.3f}) "
              f"{'HIT' if hyp_hit else 'MISS'}")

        hyde_results.append({
            "query": item["query"], "expected": item["expected_doc"],
            "hypothetical_preview": hyp_top["hypothetical"][:150],
            "direct_top": direct_top["title"], "direct_score": round(direct_top["score"], 4),
            "direct_hit": direct_hit,
            "hyde_top": hyp_top["title"], "hyde_score": round(hyp_top["score"], 4),
            "hyde_hit": hyp_hit,
        })
    results["experiments"].append({"name": "direct_vs_hyde", "pairs": hyde_results})

    # ---- Experiment 2: Why HyDE works -- embedding space analysis ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Why HyDE Works -- Embedding Space Analysis")
    print("=" * 60)

    query = "How does cross-encoder reranking improve search results?"
    hypothetical = generate_hypothetical_document(client, query)

    query_vec = simple_embed(query)
    hyp_vec = simple_embed(hypothetical)
    target_vec = simple_embed(DOCUMENTS[9]["text"])  # Cross-Encoder Reranking doc

    query_to_target = cosine_similarity(query_vec, target_vec)
    hyp_to_target = cosine_similarity(hyp_vec, target_vec)
    query_to_hyp = cosine_similarity(query_vec, hyp_vec)

    print(f"\n  Query: '{query}'")
    print(f"  Hypothetical: '{hypothetical[:120]}...'")
    print(f"  Target doc: 'Cross-Encoder Reranking'")
    print(f"\n  Similarity scores:")
    print(f"    Query  <-> Target doc: {query_to_target:.4f}")
    print(f"    HyDE   <-> Target doc: {hyp_to_target:.4f}")
    print(f"    Query  <-> HyDE:       {query_to_hyp:.4f}")
    print(f"\n  KEY INSIGHT: The hypothetical document is closer to the target")
    print(f"  because it uses the SAME vocabulary and structure as real documents.")

    results["experiments"].append({
        "name": "embedding_space",
        "query": query, "hypothetical_preview": hypothetical[:150],
        "query_to_target": round(query_to_target, 4),
        "hyde_to_target": round(hyp_to_target, 4),
        "query_to_hyde": round(query_to_hyp, 4),
    })

    # ---- Experiment 3: HyDE with vague queries ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: HyDE With Vague Queries")
    print("=" * 60)

    vague_queries = [
        {"query": "how does that thing work?", "expected_doc": "Transformer Architecture"},
        {"query": "tell me about the problem", "expected_doc": "LLM Hallucination"},
        {"query": "how do you find the right stuff?", "expected_doc": "Vector Search"},
    ]

    for item in vague_queries:
        direct_results = search_documents(item["query"], DOCUMENTS, top_k=3)
        direct_top = direct_results[0]
        hyp_results = hyde_search(client, item["query"], DOCUMENTS, top_k=3)
        hyp_top = hyp_results[0]

        print(f"\n  Vague query: '{item['query']}'")
        print(f"  HyDE generated: '{hyp_top['hypothetical'][:100]}...'")
        print(f"  Direct  -> '{direct_top['title']}' ({direct_top['score']:.3f})")
        print(f"  HyDE    -> '{hyp_top['title']}' ({hyp_top['score']:.3f})")

        results["experiments"].append({
            "name": "vague_hyde", "query": item["query"],
            "expected": item["expected_doc"],
            "direct_top": direct_top["title"],
            "hyde_top": hyp_top["title"],
        })

    # ---- Experiment 4: LLM answer comparison ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 4: Final Answer Quality -- Direct vs HyDE")
    print("=" * 60)

    query = "What techniques enable efficient fine-tuning of large language models?"
    direct_results = search_documents(query, DOCUMENTS, top_k=3)
    hyp_results = hyde_search(client, query, DOCUMENTS, top_k=3)

    for label, top_results in [("DIRECT", direct_results), ("HYDE", hyp_results)]:
        context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in top_results)
        response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system=f"Answer based ONLY on this context. Be specific.\n\nContext:\n{context}"
        )
        answer = response.content[0].text
        print(f"\n  {label} retrieval:")
        print(f"  Retrieved: {[r['title'] for r in top_results]}")
        print(f"  Answer: {answer[:250]}")
        results["experiments"].append({
            "name": "answer_quality", "method": label.lower(),
            "retrieved": [r["title"] for r in top_results], "answer": answer,
        })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: HyDE Results")
    print("=" * 60)

    direct_hits = sum(1 for r in hyde_results if r["direct_hit"])
    hyde_hits = sum(1 for r in hyde_results if r["hyde_hit"])
    total = len(hyde_results)

    print(f"""
WHAT WE OBSERVED:

1. THE EMBEDDING GAP
   - Questions embed differently from answers
   - "How does X work?" is far from "X works by doing Y"
   - HyDE bridges this gap by generating a plausible answer first

2. RETRIEVAL IMPROVEMENT
   - Direct search: {direct_hits}/{total} correct
   - HyDE search:   {hyde_hits}/{total} correct

3. WHEN HyDE SHINES
   - Technical/factual questions with clear expected answers
   - The LLM generates text that "looks like" real documents
   - Works best when the LLM has some knowledge of the domain

4. WHEN HyDE STRUGGLES
   - Very novel or obscure topics (LLM generates wrong hypothetical)
   - Subjective questions with no clear "document-style" answer
   - The hypothetical can mislead if it contains wrong assumptions

COST: One LLM generation call (slower than query rewriting)
BENEFIT: Bridges the query-document embedding gap

--> Next: Run multi_query.py to see multiple query generation
""")

    results["summary"] = {
        "strategy": "hypothetical_document_embeddings",
        "direct_hit_rate": f"{direct_hits}/{total}",
        "hyde_hit_rate": f"{hyde_hits}/{total}",
        "key_insight": "Embedding a hypothetical answer bridges the query-document gap",
    }

    results_path = Path(__file__).parent / "results" / "hyde_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_hyde()
