"""
RAG Evaluation: Measuring Faithfulness, Relevance, and Completeness

WHY THIS EXISTS:
A RAG system without evaluation is flying blind. You cannot improve what you
cannot measure. This module evaluates RAG quality across three dimensions:
  1. FAITHFULNESS: Is the answer supported by the retrieved context?
  2. RELEVANCE: Are the retrieved documents relevant to the query?
  3. COMPLETENESS: Does the answer fully address the question?

THE SOLUTION:
Use the LLM itself as an evaluator (LLM-as-judge). For each dimension,
prompt the LLM to score the output on a 1-5 scale with justification.
This creates a feedback loop for pipeline improvement.

RUN THIS:
    python3 rag_eval.py

OBSERVE:
- Faithfulness catches hallucinated claims not in the context
- Relevance catches false positive retrievals
- Completeness catches partial answers that miss key points
- The naive pipeline scores lower than the production pipeline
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


def evaluate_faithfulness(client, query, context, answer):
    """
    Score 1-5: Is every claim in the answer supported by the context?
    
    5 = All claims directly supported by context
    3 = Some claims supported, some unsupported
    1 = Answer contradicts or is unrelated to context
    """
    system_prompt = (
        "You are evaluating answer faithfulness. Check if every claim in the "
        "answer is supported by the provided context.\n\n"
        "Score 1-5:\n"
        "  5 = All claims are directly supported by the context\n"
        "  4 = Most claims supported, minor unsupported details\n"
        "  3 = Some claims supported, some not in context\n"
        "  2 = Few claims supported, mostly unsupported\n"
        "  1 = Answer contradicts or ignores the context\n\n"
        "Output format: SCORE: N\nREASON: brief explanation"
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=100,
        messages=[{"role": "user",
                   "content": f"Query: {query}\nContext: {context[:500]}\nAnswer: {answer}"}],
        system=system_prompt,
    )
    text = response.content[0].text
    try:
        score = int("".join(c for c in text.split("\n")[0] if c.isdigit())[:1])
        reason = text.split("REASON:")[-1].strip() if "REASON:" in text else text
    except (ValueError, IndexError):
        score = 3
        reason = text
    return {"score": min(max(score, 1), 5), "reason": reason[:150]}


def evaluate_relevance(client, query, retrieved_docs):
    """
    Score 1-5: Are the retrieved documents relevant to the query?
    
    5 = All retrieved documents are highly relevant
    3 = Mix of relevant and irrelevant documents
    1 = All retrieved documents are irrelevant
    """
    doc_list = "\n".join(f"- {d['title']}: {d['text'][:100]}..." for d in retrieved_docs)
    system_prompt = (
        "You are evaluating retrieval relevance. Are the retrieved documents "
        "relevant to answering the query?\n\n"
        "Score 1-5:\n"
        "  5 = All documents highly relevant\n"
        "  3 = Mix of relevant and irrelevant\n"
        "  1 = No documents are relevant\n\n"
        "Output format: SCORE: N\nREASON: brief explanation"
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=100,
        messages=[{"role": "user",
                   "content": f"Query: {query}\nRetrieved documents:\n{doc_list}"}],
        system=system_prompt,
    )
    text = response.content[0].text
    try:
        score = int("".join(c for c in text.split("\n")[0] if c.isdigit())[:1])
        reason = text.split("REASON:")[-1].strip() if "REASON:" in text else text
    except (ValueError, IndexError):
        score = 3
        reason = text
    return {"score": min(max(score, 1), 5), "reason": reason[:150]}


def evaluate_completeness(client, query, answer):
    """
    Score 1-5: Does the answer fully address all parts of the question?
    
    5 = Comprehensive answer covering all aspects
    3 = Partial answer, some aspects missing
    1 = Does not address the question at all
    """
    system_prompt = (
        "You are evaluating answer completeness. Does the answer fully "
        "address all parts of the question?\n\n"
        "Score 1-5:\n"
        "  5 = Comprehensive, covers all aspects\n"
        "  3 = Partial, some aspects missing\n"
        "  1 = Does not address the question\n\n"
        "Output format: SCORE: N\nREASON: brief explanation"
    )
    response = client.messages.create(
        model="llama3.2", max_tokens=100,
        messages=[{"role": "user",
                   "content": f"Query: {query}\nAnswer: {answer}"}],
        system=system_prompt,
    )
    text = response.content[0].text
    try:
        score = int("".join(c for c in text.split("\n")[0] if c.isdigit())[:1])
        reason = text.split("REASON:")[-1].strip() if "REASON:" in text else text
    except (ValueError, IndexError):
        score = 3
        reason = text
    return {"score": min(max(score, 1), 5), "reason": reason[:150]}


def full_rag_evaluation(client, query, retrieved_docs, context, answer):
    """Run all three evaluation dimensions."""
    faithfulness = evaluate_faithfulness(client, query, context, answer)
    relevance = evaluate_relevance(client, query, retrieved_docs)
    completeness = evaluate_completeness(client, query, answer)

    overall = round((faithfulness["score"] + relevance["score"] + completeness["score"]) / 3, 1)

    return {
        "faithfulness": faithfulness,
        "relevance": relevance,
        "completeness": completeness,
        "overall": overall,
    }


def demonstrate_rag_eval():
    """Show how to evaluate RAG pipeline quality."""
    print("=" * 60)
    print("RAG EVALUATION: Faithfulness, Relevance, Completeness")
    print("=" * 60)

    client = OllamaClient()
    results = {"experiments": [], "summary": {}}

    # ---- Experiment 1: Evaluate naive pipeline ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 1: Evaluating the Naive Pipeline")
    print("=" * 60)

    test_queries = [
        "What is the transformer architecture and how does self-attention work?",
        "How does RAG reduce LLM hallucination?",
        "how does that thing work?",
        "Compare HNSW and cross-encoder approaches to search",
    ]

    naive_scores = []
    for query in test_queries:
        retrieved = search_documents(query, DOCUMENTS, top_k=3)
        context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in retrieved)
        response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": query}],
            system=f"Answer based ONLY on this context.\n\nContext:\n{context}"
        )
        answer = response.content[0].text

        evaluation = full_rag_evaluation(client, query, retrieved, context, answer)

        print(f"\n  Query: '{query[:60]}...'")
        print(f"  Retrieved: {[r['title'] for r in retrieved]}")
        print(f"  Faithfulness:  {evaluation['faithfulness']['score']}/5 - {evaluation['faithfulness']['reason'][:80]}")
        print(f"  Relevance:     {evaluation['relevance']['score']}/5 - {evaluation['relevance']['reason'][:80]}")
        print(f"  Completeness:  {evaluation['completeness']['score']}/5 - {evaluation['completeness']['reason'][:80]}")
        print(f"  Overall:       {evaluation['overall']}/5")

        naive_scores.append({
            "query": query, "evaluation": evaluation,
            "retrieved": [r["title"] for r in retrieved],
        })
    results["experiments"].append({"name": "naive_eval", "scores": naive_scores})

    # ---- Experiment 2: Good vs bad answers ----
    print("\n" + "=" * 60)
    print("EXPERIMENT 2: Scoring Good vs Bad Answers")
    print("=" * 60)

    query = "How does the HNSW algorithm work?"
    retrieved = search_documents(query, DOCUMENTS, top_k=3)
    context = "\n---\n".join(f"[{r['title']}]: {r['text']}" for r in retrieved)

    good_answer = ("HNSW builds a multi-layer graph where each layer has fewer nodes. "
                   "Search starts at the top layer and navigates down, achieving "
                   "logarithmic search complexity for approximate nearest neighbor search.")

    bad_answer = ("HNSW uses quantum computing to instantly teleport to the nearest "
                  "vector in the database. It was invented by Albert Einstein in 1905 "
                  "and requires a GPU with at least 1TB of VRAM.")

    for label, answer in [("GOOD (grounded)", good_answer), ("BAD (hallucinated)", bad_answer)]:
        evaluation = full_rag_evaluation(client, query, retrieved, context, answer)
        print(f"\n  {label} answer:")
        print(f"  Answer: '{answer[:120]}...'")
        print(f"  Faithfulness:  {evaluation['faithfulness']['score']}/5")
        print(f"  Completeness:  {evaluation['completeness']['score']}/5")
        print(f"  Overall:       {evaluation['overall']}/5")

    # ---- Summary ----
    print("\n" + "=" * 60)
    print("ANALYSIS: RAG Evaluation Framework")
    print("=" * 60)

    avg_faith = round(sum(s["evaluation"]["faithfulness"]["score"] for s in naive_scores) / len(naive_scores), 1)
    avg_rel = round(sum(s["evaluation"]["relevance"]["score"] for s in naive_scores) / len(naive_scores), 1)
    avg_comp = round(sum(s["evaluation"]["completeness"]["score"] for s in naive_scores) / len(naive_scores), 1)
    avg_overall = round(sum(s["evaluation"]["overall"] for s in naive_scores) / len(naive_scores), 1)

    print(f"""
NAIVE PIPELINE SCORES:
  Faithfulness:  {avg_faith}/5
  Relevance:     {avg_rel}/5
  Completeness:  {avg_comp}/5
  Overall:       {avg_overall}/5

THE THREE EVALUATION DIMENSIONS:

1. FAITHFULNESS (Is it grounded?)
   - Checks every claim against the provided context
   - Catches hallucination and made-up facts
   - The most critical dimension for trust

2. RELEVANCE (Did we retrieve the right docs?)
   - Evaluates retrieval quality independently of generation
   - Catches false positives and irrelevant context
   - Helps diagnose retrieval vs generation problems

3. COMPLETENESS (Did we answer fully?)
   - Checks if all parts of the question are addressed
   - Catches partial answers and missing perspectives
   - Especially important for complex, multi-part queries

EVALUATION ENABLES:
  - A/B testing between pipeline versions
  - Regression detection when changing components
  - Identifying the weakest link in the pipeline
  - Data-driven improvement decisions

--> See results/pipeline_benchmark.md for full comparison
--> This completes Phase 10: Advanced RAG
""")

    results["summary"] = {
        "strategy": "llm_as_judge_evaluation",
        "naive_avg_scores": {
            "faithfulness": avg_faith, "relevance": avg_rel,
            "completeness": avg_comp, "overall": avg_overall,
        },
        "dimensions": ["faithfulness", "relevance", "completeness"],
        "key_insight": "You cannot improve what you cannot measure",
    }

    results_path = Path(__file__).parent / "results" / "rag_eval_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")


if __name__ == "__main__":
    demonstrate_rag_eval()
