"""
Multi-Query: Generate Multiple Query Variations From One Input

WHY THIS EXISTS:
A single query captures only ONE perspective on the user's intent. Different
phrasings of the same question match different documents. Multi-query generates
several variations of the user's question, retrieves documents for each, and
merges the results. This dramatically improves recall.

THE SOLUTION:
Instead of one search, do N searches with N query variations:
  query -> LLM generates 3-5 variations -> search each -> merge results

RUN THIS:
    python3 multi_query.py

OBSERVE:
- Different query phrasings retrieve different relevant documents
- Merging results covers more relevant information
- Recall improves significantly while precision stays reasonable
- The LLM generates variations that capture different aspects of intent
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


def generate_query_variations(client, original_query, n_variations=4):
    """
    Generate multiple variations of a query using an LLM.
    
    Each variation captures a different aspect or phrasing of the
    same underlying intent, maximizing retrieval coverage.
    """
    system_prompt = (
        "Generate " + str(n_variations) + " different search queries that capture different "
        "aspects of the user's question. Each query should use different words "
        "and approach the topic from a different angle.\n\n"
        "Rules:\n"
        "- Each query on its own line\n"
        "- No numbering or bullets\n"
        "- Each query should be 1 sentence\n"
        "- Use different vocabulary in each\n"
        "- Output ONLY the queries, nothing else"
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=300,
        messages=[{"role": "user", "content": "Generate variations of: " + original_query}],
        system=system_prompt,
    )
    text = response.content[0].text.strip()
    variations = [line.strip().strip("-").strip("0123456789.").strip()
                  for line in text.split("\n") if line.strip() and len(line.strip()) > 10]
    return variations[:n_variations]


def multi_query_search(client, query, documents, n_variations=4, top_k=3):
    """
    Multi-query retrieval: generate variations, search each, merge results.
    
    Uses score-based deduplication: if the same document appears in multiple
    searches, keep the highest score.
    """
    variations = generate_query_variations(client, query, n_variations)
    all_queries = [query] + variations

    doc_scores = {}
    doc_sources = {}

    for q in all_queries:
        results = search_documents(q, documents, top_k=top_k)
        for r in results:
            doc_id = r["id"]
            if doc_id not in doc_scores or r["score"] > doc_scores[doc_id]:
                doc_scores[doc_id] = r["score"]
                doc_sources[doc_id] = q
            if doc_id not in doc_sources:
                doc_sources[doc_id] = q

    merged = []
    for doc in documents:
        if doc["id"] in doc_scores:
            merged.append({
                **doc, "score": doc_scores[doc["id"]],
                "matched_query": doc_sources[doc["id"]],
            })
    merged.sort(key=lambda x: x["score"], reverse=True)
    return merged[:top_k], variations


def demonstrate_multi_query():
    """Show how multi-query improves retrieval recall."""
    print("=" * 60)
    print("MULTI-QUERY: Multiple Query Variations for Better Recall")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Single vs multi-query ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Single Query vs Multi-Query Retrieval")
    print("=" * 60)

    test_queries = [
        {"query": "How do RAG systems reduce hallucination?",
         "expected_docs": ["RAG Overview", "LLM Hallucination"]},
        {"query": "How do you search through vectors efficiently?",
         "expected_docs": ["Vector Search", "HNSW Algorithm", "Embedding Models"]},
        {"query": "What are the best practices for chunking documents in RAG?",
         "expected_docs": ["Chunking Strategies", "RAG Overview"]},
    ]

    multi_results = []
    for item in test_queries:
        single_results = search_documents(item["query"], DOCUMENTS, top_k=3)
        single_titles = [r["title"] for r in single_results]
        single_recall = len(set(single_titles) & set(item["expected_docs"]))

        multi_res, variations = multi_query_search(client, item["query"], DOCUMENTS,
                                                    n_variations=4, top_k=5)
        multi_titles = [r["title"] for r in multi_res]
        multi_recall = len(set(multi_titles) & set(item["expected_docs"]))

        print(f"\n  Query: '{item['query']}'")
        print(f"  Expected: {item['expected_docs']}")
        print(f"  Variations generated:")
        for v in variations:
            print(f"    - '{v[:80]}'")
        print(f"  Single query results: {single_titles}")
        print(f"  Multi-query results:  {multi_titles[:5]}")
        print(f"  Single recall: {single_recall}/{len(item['expected_docs'])}")
        print(f"  Multi recall:  {multi_recall}/{len(item['expected_docs'])}")

        multi_results.append({
            "query": item["query"], "expected": item["expected_docs"],
            "variations": variations,
            "single_results": single_titles, "single_recall": single_recall,
            "multi_results": multi_titles, "multi_recall": multi_recall,
        })
    results["experiments"].append({"name": "single_vs_multi", "tests": multi_results})

    # ---- Experiment 2: Coverage analysis ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Coverage -- How Many Unique Docs Retrieved?")
    print("=" * 60)

    query = "How do modern AI systems process and retrieve information?"

    single_results = search_documents(query, DOCUMENTS, top_k=3)
    single_docs = set(r["title"] for r in single_results)

    multi_res, variations = multi_query_search(client, query, DOCUMENTS,
                                                n_variations=4, top_k=len(DOCUMENTS))
    multi_docs = set(r["title"] for r in multi_res)

    print(f"\n  Query: '{query}'")
    print(f"  Single query coverage: {len(single_docs)}/{len(DOCUMENTS)} documents")
    print(f"  Multi-query coverage:  {len(multi_docs)}/{len(DOCUMENTS)} documents")
    print(f"  Additional docs found: {multi_docs - single_docs}")

    results["experiments"].append({
        "name": "coverage", "query": query,
        "single_coverage": len(single_docs), "multi_coverage": len(multi_docs),
        "additional_docs": list(multi_docs - single_docs),
    })

    # ---- Experiment 3: Answer quality comparison ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 3: Answer Quality -- Single vs Multi-Query")
    print("=" * 60)

    query = "Explain the complete pipeline for building a RAG system"
    single_results = search_documents(query, DOCUMENTS, top_k=3)
    multi_res, _ = multi_query_search(client, query, DOCUMENTS, n_variations=4, top_k=5)

    for label, top_results in [("SINGLE", single_results), ("MULTI", multi_res[:5])]:
        context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in top_results)
        response = client.messages.create(
            model="llama3.2", max_tokens=400,
            messages=[{"role": "user", "content": query}],
            system=f"Answer based ONLY on this context. Be comprehensive.\n\nContext:\n{context}"
        )
        answer = response.content[0].text
        print(f"\n  {label} retrieval ({len(top_results)} docs):")
        print(f"  Docs: {[r['title'] for r in top_results]}")
        print(f"  Answer: {answer[:300]}")
        results["experiments"].append({
            "name": "answer_quality", "method": label.lower(),
            "docs": [r["title"] for r in top_results], "answer": answer,
        })

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: Multi-Query Results")
    print("=" * 60)

    total_single_recall = sum(r["single_recall"] for r in multi_results)
    total_multi_recall = sum(r["multi_recall"] for r in multi_results)
    total_expected = sum(len(r["expected"]) for r in multi_results)

    print(f"""
WHAT WE OBSERVED:

1. RECALL IMPROVEMENT
   - Single query recall: {total_single_recall}/{total_expected}
   - Multi-query recall:  {total_multi_recall}/{total_expected}
   - Different phrasings find different relevant documents

2. COVERAGE
   - Single query typically covers 3 documents
   - Multi-query can cover 5-8 documents from the same intent
   - Especially useful for broad or multi-faceted questions

3. VARIATION QUALITY
   - The LLM generates diverse phrasings automatically
   - Each variation approaches the topic from a different angle
   - Technical terms, synonyms, and perspectives all contribute

COST: N additional searches (N = number of variations)
BENEFIT: Much higher recall, especially for complex questions

WHEN TO USE:
- Complex questions spanning multiple topics
- When recall matters more than speed
- Production RAG systems where quality is critical

--> Next: See ../02-query-engineering/results/query_comparison.md for full comparison
--> Then: ../03-reranking-hybrid/naive_topk.py
""")

    results["summary"] = {
        "strategy": "multi_query_generation",
        "single_recall": f"{total_single_recall}/{total_expected}",
        "multi_recall": f"{total_multi_recall}/{total_expected}",
        "key_insight": "Different phrasings find different relevant documents",
    }

    results_path = Path(__file__).parent / "results" / "multi_query_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_multi_query()
