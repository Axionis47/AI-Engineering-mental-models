"""
RAG vs Fine-Tuning: Same Task, Two Approaches

WHY THIS EXISTS:
Most engineers reach for fine-tuning when RAG would solve their problem
cheaper, faster, and with less risk. This module puts both approaches
side by side on the SAME domain task so you can see the tradeoffs.

THE PROBLEM:
You need a model to answer questions about your company's internal
policies. Do you fine-tune the model on policy documents, or do you
retrieve relevant passages at inference time?

THE SOLUTION:
Run both approaches and compare quality, latency, and maintenance cost.
Spoiler: RAG wins for knowledge tasks. Fine-tuning wins for behavior tasks.

RUN THIS:
    python rag_vs_finetune.py

OBSERVE:
- RAG provides grounded answers with source citations
- Simulated fine-tuning (minimal prompt) fails because the model
  does not actually HAVE the baked-in knowledge
- This is the core lesson: fine-tuning teaches behavior, not facts
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient

# ── Simulated company knowledge base ──────────────────────────────────

COMPANY_POLICIES = {
    "remote_work": {
        "title": "Remote Work Policy",
        "content": (
            "Employees may work remotely up to 3 days per week. "
            "Remote work requires manager approval submitted through the HR portal. "
            "Employees must be available during core hours (10 AM - 3 PM local time). "
            "Home office equipment stipend: $500 one-time, $100/year maintenance."
        ),
    },
    "pto": {
        "title": "PTO Policy",
        "content": (
            "All full-time employees receive 20 days PTO per year, accrued monthly. "
            "PTO requests must be submitted 2 weeks in advance for periods longer "
            "than 3 days. Unused PTO rolls over up to 5 days into the next year. "
            "PTO is paid out at termination for up to 10 days."
        ),
    },
    "expense": {
        "title": "Expense Reimbursement Policy",
        "content": (
            "Business expenses over $50 require pre-approval. "
            "Receipts must be submitted within 30 days. "
            "Travel meals: up to $75/day domestic, $100/day international. "
            "Reimbursement processed within 2 pay cycles after approval."
        ),
    },
    "security": {
        "title": "Information Security Policy",
        "content": (
            "All employees must use company-provided VPN for remote access. "
            "Passwords must be at least 16 characters with MFA enabled. "
            "Customer data must not be stored on personal devices. "
            "Security incidents must be reported within 1 hour to security@company.com."
        ),
    },
}

DOMAIN_QUESTIONS = [
    "How many days per week can I work from home?",
    "What is the home office equipment stipend?",
    "How much PTO do I get per year?",
    "What happens to unused PTO at the end of the year?",
    "What is the daily meal allowance for international travel?",
    "How do I report a security incident?",
]


def simple_retriever(query: str) -> str:
    """
    A naive keyword-based retriever. In production you would use
    embeddings and a vector store, but this demonstrates the concept.
    """
    query_lower = query.lower()

    # Score each policy by keyword overlap
    scores = {}
    for key, policy in COMPANY_POLICIES.items():
        text = (policy["title"] + " " + policy["content"]).lower()
        score = sum(1 for word in query_lower.split() if word in text)
        scores[key] = score

    # Return the best-matching policy
    best_key = max(scores, key=scores.get)
    policy = COMPANY_POLICIES[best_key]
    return f"[Source: {policy['title']}]\n{policy['content']}"


def rag_approach(client: OllamaClient, question: str) -> dict:
    """
    RAG: Retrieve relevant context, then generate an answer grounded
    in that context. The model SEES the knowledge at inference time.
    """
    start = time.time()

    # Step 1: Retrieve
    context = simple_retriever(question)

    # Step 2: Generate with context
    prompt = (
        f"You are an HR assistant. Answer the employee's question using ONLY "
        f"the provided policy document. If the answer is not in the document, "
        f"say so.\n\n"
        f"Policy Document:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    response = client.messages.create(
        model="llama3.2",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.content[0].text
    elapsed = time.time() - start

    return {
        "approach": "RAG",
        "question": question,
        "retrieved_context": context,
        "answer": answer.strip(),
        "latency_seconds": round(elapsed, 2),
    }


def finetune_simulation(client: OllamaClient, question: str) -> dict:
    """
    Simulated fine-tuning: Ask the model the question with minimal
    prompting, as if the knowledge were 'baked in' from fine-tuning.

    This FAILS because fine-tuning on domain documents does not reliably
    memorize facts. It teaches style and behavior, not knowledge.
    """
    start = time.time()

    # Minimal prompt -- no context provided.
    # A truly fine-tuned model would have seen these policies during training,
    # but it would NOT reliably recall exact numbers and details.
    prompt = (
        f"You are an HR assistant for our company. Answer the following "
        f"question accurately based on company policy.\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    response = client.messages.create(
        model="llama3.2",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}],
    )
    answer = response.content[0].text
    elapsed = time.time() - start

    return {
        "approach": "Simulated Fine-Tune (no context)",
        "question": question,
        "retrieved_context": None,
        "answer": answer.strip(),
        "latency_seconds": round(elapsed, 2),
    }


def demonstrate_rag_vs_finetune():
    """
    Run the same domain questions through both approaches and compare.
    """
    print("=" * 60)
    print("RAG vs FINE-TUNING: Same Task, Two Approaches")
    print("=" * 60)
    print()
    print("SCENARIO: Answer employee questions about company policies.")
    print("We have 4 policy documents in our knowledge base.")
    print()

    client = OllamaClient()
    all_results = []

    for i, question in enumerate(DOMAIN_QUESTIONS, 1):
        print(f"\n{'='*60}")
        print(f"QUESTION {i}: {question}")
        print("=" * 60)

        # RAG approach
        rag_result = rag_approach(client, question)
        print(f"\n[RAG APPROACH]")
        print(f"  Retrieved: {rag_result['retrieved_context'][:80]}...")
        print(f"  Answer: {rag_result['answer'][:200]}")
        print(f"  Latency: {rag_result['latency_seconds']}s")

        # Fine-tune simulation
        ft_result = finetune_simulation(client, question)
        print(f"\n[SIMULATED FINE-TUNE APPROACH]")
        print(f"  Context: None (knowledge should be 'baked in')")
        print(f"  Answer: {ft_result['answer'][:200]}")
        print(f"  Latency: {ft_result['latency_seconds']}s")

        all_results.append({"question": question, "rag": rag_result, "finetune": ft_result})

    # ── Analysis ──────────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print("ANALYSIS: RAG vs Fine-Tuning")
    print("=" * 60)

    print("""
WHAT YOU JUST SAW:

1. RAG answers are GROUNDED -- they cite specific policy details because
   the model literally sees the policy text in its context window.

2. Fine-tune simulation answers are HALLUCINATED -- the model invents
   plausible-sounding policies because it has no actual knowledge of
   YOUR specific company policies.

3. This is the fundamental asymmetry:
   - RAG changes what the model SEES  --> good for knowledge
   - Fine-tuning changes what the model IS  --> good for behavior

WHEN FINE-TUNING ACTUALLY WINS:

- Consistent output FORMAT (always respond in JSON)
- Consistent TONE (formal, casual, brand voice)
- Task-specific BEHAVIOR (classify, extract, transform)
- SPEED at inference (no retrieval step needed)

WHEN RAG WINS:

- Factual KNOWLEDGE (policies, docs, data)
- UPDATABLE information (new docs, no retraining)
- TRACEABLE answers (cite sources)
- COST (no training compute needed)
""")

    # ── Save results ──────────────────────────────────────────────────

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "rag_vs_finetune.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print(f"Results saved to {results_dir / 'rag_vs_finetune.json'}")


if __name__ == "__main__":
    demonstrate_rag_vs_finetune()
