"""
Direct Answer: The Baseline

WHY THIS EXISTS:
This shows what happens when we ask LLMs to answer immediately
without structured reasoning. It's our baseline to improve upon.

THE PROBLEM:
Complex questions require multi-step reasoning.
Direct answers often miss steps or make errors.

RUN THIS:
    python3 direct_answer.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Quick answers, but often incomplete reasoning
- Errors on multi-step problems
- No visibility into thought process
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
from dotenv import load_dotenv
import json
import time

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# Test questions of varying complexity
REASONING_TESTS = [
    {
        "category": "Simple Math",
        "question": "What is 15% of 80?",
        "correct_answer": 12,
        "difficulty": "easy"
    },
    {
        "category": "Multi-step Math",
        "question": "A store has a 20% off sale. If an item originally costs $85 and you have a $10 coupon that applies after the discount, how much do you pay?",
        "correct_answer": 58,  # 85 * 0.8 = 68, then 68 - 10 = 58
        "difficulty": "medium"
    },
    {
        "category": "Logic Puzzle",
        "question": "If all roses are flowers, and some flowers fade quickly, can we conclude that some roses fade quickly?",
        "correct_answer": "No - we cannot conclude this. While all roses are flowers, the flowers that fade quickly might not include any roses.",
        "difficulty": "medium"
    },
    {
        "category": "Word Problem",
        "question": "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left?",
        "correct_answer": 9,  # Trick question: "all but 9" means 9 remain
        "difficulty": "tricky"
    },
    {
        "category": "Sequential Reasoning",
        "question": "In a race, you overtake the person in 2nd place. What position are you now in?",
        "correct_answer": "2nd place",  # You take their position, not 1st
        "difficulty": "tricky"
    },
    {
        "category": "Complex Calculation",
        "question": "A train leaves Station A at 9:00 AM traveling at 60 mph. Another train leaves Station B (which is 180 miles from A) at 10:00 AM traveling toward A at 40 mph. At what time do they meet?",
        "correct_answer": "11:12 AM",
        # At 10 AM, train A has traveled 60 miles, leaving 120 miles between them
        # Combined speed: 100 mph, time to meet: 1.2 hours = 1 hour 12 min
        # 10:00 AM + 1:12 = 11:12 AM
        "difficulty": "hard"
    }
]


def ask_direct(client: OllamaClient, question: str) -> dict:
    """Ask a question expecting a direct answer."""

    prompt = f"""Answer this question directly and concisely:

{question}

Provide your answer immediately without lengthy explanations."""

    start_time = time.time()

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=300,
        messages=[{"role": "user", "content": prompt}]
    )

    elapsed = time.time() - start_time

    return {
        "answer": response.content[0].text,
        "time": elapsed,
        "tokens_used": response.usage.output_tokens
    }


def evaluate_answer(response: str, correct_answer, question_type: str) -> dict:
    """Simple evaluation of answer correctness."""
    response_lower = response.lower()

    if isinstance(correct_answer, (int, float)):
        # Check if the number appears in the response
        correct_str = str(correct_answer)
        is_correct = correct_str in response or str(float(correct_answer)) in response

        # Also check for common formats
        if isinstance(correct_answer, int):
            is_correct = is_correct or f"${correct_answer}" in response

    else:
        # String matching for text answers
        correct_lower = str(correct_answer).lower()
        key_words = correct_lower.split()[:3]  # First few words
        is_correct = all(word in response_lower for word in key_words)

    return {
        "likely_correct": is_correct,
        "expected": correct_answer
    }


def demonstrate_direct_answer():
    """Show the limitations of direct answering."""
    print("=" * 60)
    print("DIRECT ANSWER: The Baseline")
    print("=" * 60)
    print()
    print("Asking questions without encouraging step-by-step reasoning...")
    print()

    client = get_client()
    results = []

    for test in REASONING_TESTS:
        print(f"\n{'='*60}")
        print(f"Category: {test['category']} ({test['difficulty']})")
        print(f"Question: {test['question']}")
        print("-" * 40)

        response = ask_direct(client, test["question"])
        evaluation = evaluate_answer(response["answer"], test["correct_answer"], test["category"])

        result = {
            **test,
            "response": response["answer"],
            "time": response["time"],
            "evaluation": evaluation
        }
        results.append(result)

        status = "✅" if evaluation["likely_correct"] else "❌"
        print(f"\nAnswer: {response['answer'][:200]}{'...' if len(response['answer']) > 200 else ''}")
        print(f"\nExpected: {test['correct_answer']}")
        print(f"Status: {status}")
        print(f"Time: {response['time']:.2f}s")

    # Summary
    correct_count = sum(1 for r in results if r["evaluation"]["likely_correct"])
    total = len(results)

    print()
    print("=" * 60)
    print("ANALYSIS: Direct Answer Performance")
    print("=" * 60)
    print(f"""
RESULTS: {correct_count}/{total} likely correct ({100*correct_count/total:.0f}%)

BY DIFFICULTY:
""")

    for difficulty in ["easy", "medium", "tricky", "hard"]:
        diff_results = [r for r in results if r["difficulty"] == difficulty]
        if diff_results:
            diff_correct = sum(1 for r in diff_results if r["evaluation"]["likely_correct"])
            print(f"  {difficulty.upper():8}: {diff_correct}/{len(diff_results)}")

    print("""
OBSERVATIONS:

1. SPEED VS ACCURACY TRADEOFF
   Direct answers are fast but may miss nuances.
   Complex problems need more thought.

2. HIDDEN REASONING
   When the model gets it right, we don't see HOW.
   When it gets it wrong, we don't see WHERE.

3. TRICK QUESTIONS
   Problems that seem simple but have twists
   often catch direct answering off guard.

4. MULTI-STEP PROBLEMS
   Each step is a chance for error.
   Without explicit steps, errors compound silently.

THE QUESTION:
Can we improve accuracy by making reasoning explicit?

→ Next: Run chain_of_thought.py to see the difference
""")

    # Save results
    with open("results/direct_answer_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/direct_answer_results.json")

    return results


if __name__ == "__main__":
    demonstrate_direct_answer()