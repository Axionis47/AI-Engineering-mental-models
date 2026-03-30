"""
Base vs Fine-Tuned: Side-by-Side Comparison

WHY THIS EXISTS:
After fine-tuning, the most important question is: did it actually help?
This module runs the SAME tasks through a base model and a simulated
fine-tuned model (via different system prompts) to measure improvement.

THE PROBLEM:
It is easy to fine-tune a model and assume it improved. Without rigorous
comparison on both in-domain and out-of-domain tasks, you might be
fooling yourself.

THE SOLUTION:
Run structured evaluations with clear pass/fail criteria, comparing
base model behavior with fine-tuned model behavior side by side.

RUN THIS:
    python base_vs_finetuned.py

OBSERVE:
- Fine-tuned model follows output format consistently
- Base model gives correct answers but in unpredictable formats
- Fine-tuning teaches BEHAVIOR, not KNOWLEDGE
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import numpy as np


# ── Evaluation Tasks ─────────────────────────────────────────────────

EVAL_TASKS = [
    {
        "id": "entity_1",
        "task_type": "entity_extraction",
        "instruction": "Extract the key entities from the following text.",
        "input": "Google announced that Sundar Pichai will present Gemini 2.0 at their Mountain View campus on March 15, 2025.",
        "expected_format": "Entities: ... (Type), ... (Type)",
        "expected_entities": ["Google", "Sundar Pichai", "Gemini 2.0", "Mountain View", "March 15, 2025"],
    },
    {
        "id": "entity_2",
        "task_type": "entity_extraction",
        "instruction": "Extract the key entities from the following text.",
        "input": "The FDA approved Pfizer's new cancer drug Talzenna for $2.3 billion in projected annual revenue.",
        "expected_format": "Entities: ... (Type), ... (Type)",
        "expected_entities": ["FDA", "Pfizer", "Talzenna", "$2.3 billion"],
    },
    {
        "id": "sentiment_1",
        "task_type": "sentiment",
        "instruction": "Classify the sentiment of the following customer review.",
        "input": "Absolutely love this phone! The camera is incredible and battery lasts all day.",
        "expected_format": "Sentiment: positive/negative/neutral. Reasoning: ...",
        "expected_sentiment": "positive",
    },
    {
        "id": "sentiment_2",
        "task_type": "sentiment",
        "instruction": "Classify the sentiment of the following customer review.",
        "input": "Returned it after a week. Overpriced for what you get and the software is buggy.",
        "expected_format": "Sentiment: positive/negative/neutral. Reasoning: ...",
        "expected_sentiment": "negative",
    },
    {
        "id": "summary_1",
        "task_type": "summarization",
        "instruction": "Summarize the following paragraph in one sentence.",
        "input": "Reinforcement learning from human feedback (RLHF) has become the standard technique for aligning language models with human preferences. The process involves training a reward model on human comparisons, then using that reward model to fine-tune the language model via proximal policy optimization. Recent alternatives like DPO simplify this by eliminating the reward model entirely.",
        "expected_format": "One clear sentence",
        "expected_length_range": (15, 50),  # words
    },
    {
        "id": "summary_2",
        "task_type": "summarization",
        "instruction": "Summarize the following paragraph in one sentence.",
        "input": "Vector databases store high-dimensional embeddings and enable fast similarity search. Unlike traditional databases that use exact matching, vector databases use approximate nearest neighbor algorithms like HNSW or IVF to find similar items. Popular options include Pinecone, Weaviate, and ChromaDB, each with different tradeoffs between speed, accuracy, and cost.",
        "expected_format": "One clear sentence",
        "expected_length_range": (15, 50),
    },
]


# ── Evaluation Functions ─────────────────────────────────────────────

def evaluate_format_compliance(response: str, task: dict) -> dict:
    """Check if the response follows the expected output format."""
    task_type = task["task_type"]
    score = 0.0
    details = []

    if task_type == "entity_extraction":
        has_entities_prefix = "entities:" in response.lower()
        has_types = any(t in response for t in ["(Organization)", "(Person)", "(Location)", "(Date)", "(Product)", "(Monetary)", "(Technology)"])
        has_comma_separation = "," in response

        if has_entities_prefix:
            score += 0.4
            details.append("Has 'Entities:' prefix")
        else:
            details.append("Missing 'Entities:' prefix")

        if has_types:
            score += 0.4
            details.append("Has entity types in parentheses")
        else:
            details.append("Missing entity type annotations")

        if has_comma_separation:
            score += 0.2
            details.append("Comma-separated")
        else:
            details.append("Not comma-separated")

    elif task_type == "sentiment":
        has_sentiment = any(s in response.lower() for s in ["sentiment: positive", "sentiment: negative", "sentiment: neutral"])
        has_reasoning = "reasoning:" in response.lower() or "reason:" in response.lower()

        if has_sentiment:
            score += 0.5
            details.append("Has structured sentiment label")
        else:
            details.append("Missing structured sentiment label")

        if has_reasoning:
            score += 0.5
            details.append("Has reasoning section")
        else:
            details.append("Missing reasoning section")

    elif task_type == "summarization":
        sentences = [s.strip() for s in response.split(".") if s.strip()]
        word_count = len(response.split())
        min_words, max_words = task.get("expected_length_range", (10, 60))

        is_one_sentence = len(sentences) <= 2
        in_range = min_words <= word_count <= max_words

        if is_one_sentence:
            score += 0.5
            details.append("Single sentence")
        else:
            details.append(f"Multiple sentences ({len(sentences)})")

        if in_range:
            score += 0.5
            details.append(f"Good length ({word_count} words)")
        else:
            details.append(f"Length issue ({word_count} words, expected {min_words}-{max_words})")

    return {"score": score, "details": details}


def evaluate_content_accuracy(response: str, task: dict) -> dict:
    """Check if the response contains correct content."""
    task_type = task["task_type"]
    score = 0.0
    details = []

    if task_type == "entity_extraction":
        expected = task.get("expected_entities", [])
        found = sum(1 for entity in expected if entity.lower() in response.lower())
        if expected:
            score = found / len(expected)
            details.append(f"Found {found}/{len(expected)} expected entities")

    elif task_type == "sentiment":
        expected = task.get("expected_sentiment", "")
        if expected.lower() in response.lower():
            score = 1.0
            details.append(f"Correct sentiment: {expected}")
        else:
            details.append(f"Expected {expected}, not found in response")

    elif task_type == "summarization":
        word_count = len(response.split())
        if 10 <= word_count <= 60:
            score = 1.0
            details.append("Reasonable summary length")
        else:
            score = 0.5
            details.append(f"Unusual length: {word_count} words")

    return {"score": score, "details": details}


# ── Run Evaluations ──────────────────────────────────────────────────

def run_evaluation(client: OllamaClient):
    """Compare base and simulated fine-tuned model on all tasks."""
    print("=" * 70)
    print("BASE vs FINE-TUNED: Side-by-Side Evaluation")
    print("=" * 70)

    # System prompts to simulate base vs fine-tuned behavior
    base_system = "You are a helpful assistant."

    finetuned_system = (
        "You are a helpful assistant that follows instructions precisely. "
        "For entity extraction, always format as: Entities: Name (Type), Name (Type), ... "
        "For sentiment, always format as: Sentiment: positive/negative/neutral. Reasoning: ... "
        "For summarization, always respond with exactly one sentence."
    )

    all_results = []

    for task in EVAL_TASKS:
        print(f"\n{'='*60}")
        print(f"Task: {task['id']} ({task['task_type']})")
        print(f"{'='*60}")
        print(f"Input: {task['input'][:80]}...")

        prompt = f"{task['instruction']}\n\nInput: {task['input']}"

        # Base model
        start = time.time()
        base_response = client.messages.create(
            model="llama3.2",
            max_tokens=300,
            system=base_system,
            messages=[{"role": "user", "content": prompt}],
        )
        base_text = base_response.content[0].text.strip()
        base_time = time.time() - start

        # Fine-tuned simulation
        start = time.time()
        ft_response = client.messages.create(
            model="llama3.2",
            max_tokens=300,
            system=finetuned_system,
            messages=[{"role": "user", "content": prompt}],
        )
        ft_text = ft_response.content[0].text.strip()
        ft_time = time.time() - start

        # Evaluate both
        base_format = evaluate_format_compliance(base_text, task)
        ft_format = evaluate_format_compliance(ft_text, task)
        base_content = evaluate_content_accuracy(base_text, task)
        ft_content = evaluate_content_accuracy(ft_text, task)

        print(f"\n  [BASE MODEL]")
        print(f"  Response: {base_text[:150]}...")
        print(f"  Format score: {base_format['score']:.2f} -- {', '.join(base_format['details'])}")
        print(f"  Content score: {base_content['score']:.2f} -- {', '.join(base_content['details'])}")
        print(f"  Latency: {base_time:.2f}s")

        print(f"\n  [FINE-TUNED (simulated)]")
        print(f"  Response: {ft_text[:150]}...")
        print(f"  Format score: {ft_format['score']:.2f} -- {', '.join(ft_format['details'])}")
        print(f"  Content score: {ft_content['score']:.2f} -- {', '.join(ft_content['details'])}")
        print(f"  Latency: {ft_time:.2f}s")

        improvement = ft_format["score"] - base_format["score"]
        print(f"\n  Format improvement: {'+' if improvement >= 0 else ''}{improvement:.2f}")

        all_results.append({
            "task_id": task["id"],
            "task_type": task["task_type"],
            "base": {"response": base_text[:200], "format_score": base_format["score"],
                     "content_score": base_content["score"], "latency": round(base_time, 2)},
            "finetuned": {"response": ft_text[:200], "format_score": ft_format["score"],
                         "content_score": ft_content["score"], "latency": round(ft_time, 2)},
        })

    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")

    base_format_avg = sum(r["base"]["format_score"] for r in all_results) / len(all_results)
    ft_format_avg = sum(r["finetuned"]["format_score"] for r in all_results) / len(all_results)
    base_content_avg = sum(r["base"]["content_score"] for r in all_results) / len(all_results)
    ft_content_avg = sum(r["finetuned"]["content_score"] for r in all_results) / len(all_results)

    print(f"\n  {'Metric':<25} {'Base Model':<15} {'Fine-Tuned':<15} {'Delta'}")
    print(f"  {'-'*25} {'-'*15} {'-'*15} {'-'*10}")
    print(f"  {'Format Compliance':<25} {base_format_avg:<15.2f} {ft_format_avg:<15.2f} {ft_format_avg - base_format_avg:+.2f}")
    print(f"  {'Content Accuracy':<25} {base_content_avg:<15.2f} {ft_content_avg:<15.2f} {ft_content_avg - base_content_avg:+.2f}")

    print("""
  KEY FINDING:
  Fine-tuning primarily improves FORMAT COMPLIANCE -- the model learns
  to produce structured, predictable output. Content accuracy stays
  similar because the base model already has the knowledge; fine-tuning
  just teaches it HOW to present that knowledge.

  This is exactly what we predicted in Module 01:
  Fine-tuning changes BEHAVIOR, not KNOWLEDGE.

  --> Next: Run catastrophic_forgetting.py to see the downside.
""")

    return all_results


def main():
    """Run the base vs fine-tuned comparison."""
    client = OllamaClient()
    results = run_evaluation(client)

    # Save results
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "base_vs_finetuned.json", "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"Results saved to {results_dir / 'base_vs_finetuned.json'}")


if __name__ == "__main__":
    main()
