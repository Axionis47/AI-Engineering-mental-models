"""
RAG vs Fine-Tuning vs Prompt Engineering: Head-to-Head Comparison

WHY THIS EXISTS:
Theory says "use the simplest approach." But what does that look like
in practice? This demo runs the SAME task with three different approaches
and compares quality, latency, and cost.

THE TASK:
Answer domain-specific questions about a fictional company's policies.
- Prompt Engineering: stuff the policy into the prompt
- RAG: retrieve relevant chunks from a vector store
- (Simulated) Fine-Tuning: model that "learned" the policies

RUN THIS:
    python3 rag_vs_finetune_vs_prompt.py

OBSERVE:
- Prompt engineering works surprisingly well for small knowledge bases
- RAG handles large/changing knowledge but adds latency
- Fine-tuning is overkill for most knowledge retrieval tasks
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient


# ============================================================
# KNOWLEDGE BASE (Fictional Company Policies)
# ============================================================

POLICIES = {
    "vacation": "Employees receive 20 days of paid vacation per year. Unused days carry over up to 5 days. Vacation requests must be submitted 2 weeks in advance through the HR portal.",
    "remote_work": "Employees may work remotely up to 3 days per week. Remote work requires manager approval. All-hands meetings on Tuesdays and Thursdays are mandatory in-office.",
    "expenses": "Business expenses over $50 require manager pre-approval. Receipts must be submitted within 30 days. Travel meals are capped at $75 per day.",
    "promotion": "Promotion reviews happen twice yearly in March and September. Employees must have at least 12 months in their current role. Self-nominations are encouraged.",
    "parental_leave": "Primary caregivers receive 16 weeks paid leave. Secondary caregivers receive 8 weeks. Leave must begin within 12 months of birth or adoption.",
}

QUESTIONS = [
    {"q": "How many vacation days do I get?", "topic": "vacation", "expected_key": "20 days"},
    {"q": "Can I work from home on Monday?", "topic": "remote_work", "expected_key": "3 days per week"},
    {"q": "Do I need approval for a $30 lunch?", "topic": "expenses", "expected_key": "$50"},
    {"q": "When are promotion reviews?", "topic": "promotion", "expected_key": "March and September"},
    {"q": "How much parental leave does a father get?", "topic": "parental_leave", "expected_key": "8 weeks"},
]


def get_client() -> OllamaClient:
    return OllamaClient()


# ============================================================
# APPROACH 1: PROMPT ENGINEERING (stuff everything in context)
# ============================================================

def prompt_engineering_approach(client: OllamaClient, question: str) -> dict:
    """Put ALL policies in the system prompt and ask the question."""
    all_policies = "\n\n".join(
        f"**{k.replace('_', ' ').title()}**: {v}" for k, v in POLICIES.items()
    )
    system = f"You are an HR assistant. Answer based ONLY on these company policies:\n\n{all_policies}\n\nBe concise."

    start = time.perf_counter()
    response = client.messages.create(
        model="llama3.2",
        max_tokens=200,
        system=system,
        messages=[{"role": "user", "content": question}],
    )
    elapsed = (time.perf_counter() - start) * 1000

    answer = response.content[0].text
    tokens = response.usage.input_tokens + response.usage.output_tokens
    return {"answer": answer, "latency_ms": elapsed, "tokens": tokens, "approach": "Prompt Engineering"}


# ============================================================
# APPROACH 2: RAG (retrieve relevant policy, then answer)
# ============================================================

def simple_keyword_search(query: str, documents: dict, top_k: int = 1) -> list:
    """Minimal keyword-based retrieval (stand-in for vector search)."""
    query_words = set(query.lower().split())
    scores = []
    for key, text in documents.items():
        doc_words = set(text.lower().split())
        overlap = len(query_words & doc_words)
        scores.append((key, text, overlap))
    scores.sort(key=lambda x: x[2], reverse=True)
    return scores[:top_k]


def rag_approach(client: OllamaClient, question: str) -> dict:
    """Retrieve the most relevant policy, then answer."""
    start = time.perf_counter()

    # Retrieval step
    retrieved = simple_keyword_search(question, POLICIES, top_k=2)
    context = "\n\n".join(f"**{r[0]}**: {r[1]}" for r in retrieved)

    # Generation step
    system = f"You are an HR assistant. Answer based ONLY on this retrieved context:\n\n{context}\n\nBe concise."
    response = client.messages.create(
        model="llama3.2",
        max_tokens=200,
        system=system,
        messages=[{"role": "user", "content": question}],
    )
    elapsed = (time.perf_counter() - start) * 1000

    answer = response.content[0].text
    tokens = response.usage.input_tokens + response.usage.output_tokens
    return {
        "answer": answer,
        "latency_ms": elapsed,
        "tokens": tokens,
        "retrieved_topics": [r[0] for r in retrieved],
        "approach": "RAG",
    }


# ============================================================
# APPROACH 3: SIMULATED FINE-TUNING (no retrieval, compact prompt)
# ============================================================

def simulated_finetune_approach(client: OllamaClient, question: str) -> dict:
    """
    Simulate a fine-tuned model by using a minimal system prompt.

    A real fine-tuned model would have the policies baked into its weights.
    We simulate this by giving it a short persona prompt (no policies)
    to show that without the knowledge, it falls back to hallucination.
    """
    system = (
        "You are a fine-tuned HR assistant for Acme Corp. "
        "Answer questions about company policies accurately and concisely. "
        "If you don't know, say so."
    )

    start = time.perf_counter()
    response = client.messages.create(
        model="llama3.2",
        max_tokens=200,
        system=system,
        messages=[{"role": "user", "content": question}],
    )
    elapsed = (time.perf_counter() - start) * 1000

    answer = response.content[0].text
    tokens = response.usage.input_tokens + response.usage.output_tokens
    return {"answer": answer, "latency_ms": elapsed, "tokens": tokens, "approach": "Simulated Fine-Tune"}


# ============================================================
# COMPARISON
# ============================================================

def demonstrate_comparison():
    """Run all three approaches on the same questions and compare."""
    print("=" * 60)
    print("HEAD-TO-HEAD: RAG vs Fine-Tuning vs Prompt Engineering")
    print("=" * 60)
    print()
    print("Task: Answer HR policy questions for a fictional company")
    print("Model: llama3.2 (Ollama)")
    print()

    client = get_client()
    all_results = []

    for i, q in enumerate(QUESTIONS):
        print(f"\n{'='*60}")
        print(f"QUESTION {i+1}: {q['q']}")
        print(f"Expected key info: {q['expected_key']}")
        print("=" * 60)

        approaches = [
            ("Prompt Eng", prompt_engineering_approach(client, q["q"])),
            ("RAG", rag_approach(client, q["q"])),
            ("Fine-Tune*", simulated_finetune_approach(client, q["q"])),
        ]

        for name, result in approaches:
            answer_preview = result["answer"][:150].replace("\n", " ")
            has_key = q["expected_key"].lower() in result["answer"].lower()
            print(f"\n  [{name}]")
            print(f"    Answer: {answer_preview}...")
            print(f"    Contains key info: {'✅' if has_key else '❌'}")
            print(f"    Latency: {result['latency_ms']:.0f}ms | Tokens: {result['tokens']}")

        all_results.append({
            "question": q["q"],
            "expected_key": q["expected_key"],
            "results": {name: result for name, result in approaches},
        })

    # Summary
    print("\n" + "=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    print("""
WHAT WE LEARNED:

1. PROMPT ENGINEERING works well when the knowledge base is small
   enough to fit in context. It's the fastest to set up and often
   the best starting point.

2. RAG adds latency (retrieval step) but scales to large knowledge
   bases. It's the right choice when knowledge changes or is too
   large for a single prompt.

3. SIMULATED FINE-TUNING (without actual training data) shows the
   core limitation: the model doesn't HAVE the company's policies
   in its weights. It must hallucinate or refuse.

THE DECISION FRAMEWORK:
   Small, static knowledge  → Prompt Engineering
   Large or changing knowledge → RAG
   Need to change model BEHAVIOR → Fine-Tuning
   (Not knowledge — behavior: tone, format, reasoning style)

* The fine-tune column simulates a model without access to policies.
  Real fine-tuning would bake knowledge in, but requires retraining
  whenever policies change — making it impractical for dynamic knowledge.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/three_way_comparison.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)
    print("Results saved to results/three_way_comparison.json")


if __name__ == "__main__":
    demonstrate_comparison()
