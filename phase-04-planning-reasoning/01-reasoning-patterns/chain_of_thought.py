"""
Chain-of-Thought: Step-by-Step Reasoning

WHY THIS EXISTS:
This demonstrates the power of explicit reasoning.
By asking the LLM to think step-by-step, we dramatically
improve accuracy on complex problems.

THE INSIGHT:
"Let's think step by step" is one of the most powerful
prompting techniques discovered. It forces the model to
show its work, catching errors along the way.

RUN THIS:
    python3 chain_of_thought.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Same questions as direct_answer.py
- But now with explicit reasoning steps
- Compare the accuracy improvement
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

# Same test questions as direct_answer.py for fair comparison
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
        "correct_answer": 58,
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
        "correct_answer": 9,
        "difficulty": "tricky"
    },
    {
        "category": "Sequential Reasoning",
        "question": "In a race, you overtake the person in 2nd place. What position are you now in?",
        "correct_answer": "2nd place",
        "difficulty": "tricky"
    },
    {
        "category": "Complex Calculation",
        "question": "A train leaves Station A at 9:00 AM traveling at 60 mph. Another train leaves Station B (which is 180 miles from A) at 10:00 AM traveling toward A at 40 mph. At what time do they meet?",
        "correct_answer": "11:12 AM",
        "difficulty": "hard"
    }
]


def ask_with_cot(client: OllamaClient, question: str) -> dict:
    """Ask a question with chain-of-thought prompting."""

    prompt = f"""Solve this problem step by step. Show your reasoning clearly.

Question: {question}

Let's think through this step by step:
1. First, identify what we're asked to find
2. List the key information given
3. Work through the solution systematically
4. State the final answer clearly

Your response:"""

    start_time = time.time()

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=800,
        messages=[{"role": "user", "content": prompt}]
    )

    elapsed = time.time() - start_time

    return {
        "answer": response.content[0].text,
        "time": elapsed,
        "tokens_used": response.usage.output_tokens
    }


def extract_reasoning_steps(response: str) -> list:
    """Extract the reasoning steps from a CoT response."""
    lines = response.strip().split('\n')
    steps = []

    for line in lines:
        line = line.strip()
        # Look for numbered steps or bullet points
        if line and (line[0].isdigit() or line.startswith('-') or line.startswith('•')):
            steps.append(line)
        # Also capture lines that start with key reasoning words
        elif any(line.lower().startswith(word) for word in ['first', 'then', 'next', 'finally', 'therefore', 'so', 'thus']):
            steps.append(line)

    return steps if steps else ["(Reasoning not clearly structured)"]


def evaluate_answer(response: str, correct_answer, question_type: str) -> dict:
    """Evaluate answer correctness."""
    response_lower = response.lower()

    if isinstance(correct_answer, (int, float)):
        correct_str = str(correct_answer)
        is_correct = correct_str in response or str(float(correct_answer)) in response
        if isinstance(correct_answer, int):
            is_correct = is_correct or f"${correct_answer}" in response
    else:
        correct_lower = str(correct_answer).lower()
        key_words = correct_lower.split()[:3]
        is_correct = all(word in response_lower for word in key_words)

    return {
        "likely_correct": is_correct,
        "expected": correct_answer
    }


def demonstrate_chain_of_thought():
    """Show how chain-of-thought improves reasoning."""
    print("=" * 60)
    print("CHAIN-OF-THOUGHT: Step-by-Step Reasoning")
    print("=" * 60)
    print()
    print("Same questions, but now asking for explicit reasoning...")
    print()

    client = get_client()
    results = []

    for test in REASONING_TESTS:
        print(f"\n{'='*60}")
        print(f"Category: {test['category']} ({test['difficulty']})")
        print(f"Question: {test['question']}")
        print("-" * 40)

        response = ask_with_cot(client, test["question"])
        evaluation = evaluate_answer(response["answer"], test["correct_answer"], test["category"])
        steps = extract_reasoning_steps(response["answer"])

        result = {
            **test,
            "response": response["answer"],
            "reasoning_steps": steps,
            "time": response["time"],
            "evaluation": evaluation
        }
        results.append(result)

        print(f"\nReasoning Steps Found: {len(steps)}")
        for i, step in enumerate(steps[:5], 1):  # Show first 5 steps
            print(f"  {i}. {step[:70]}{'...' if len(step) > 70 else ''}")
        if len(steps) > 5:
            print(f"  ... and {len(steps) - 5} more steps")

        print(f"\nFull Response Preview:")
        print(f"  {response['answer'][:300]}{'...' if len(response['answer']) > 300 else ''}")

        status = "✅" if evaluation["likely_correct"] else "❌"
        print(f"\nExpected: {test['correct_answer']}")
        print(f"Status: {status}")
        print(f"Time: {response['time']:.2f}s")

    # Summary
    correct_count = sum(1 for r in results if r["evaluation"]["likely_correct"])
    total = len(results)
    avg_steps = sum(len(r["reasoning_steps"]) for r in results) / total

    print()
    print("=" * 60)
    print("ANALYSIS: Chain-of-Thought Performance")
    print("=" * 60)
    print(f"""
RESULTS: {correct_count}/{total} likely correct ({100*correct_count/total:.0f}%)
Average reasoning steps: {avg_steps:.1f}

BY DIFFICULTY:
""")

    for difficulty in ["easy", "medium", "tricky", "hard"]:
        diff_results = [r for r in results if r["difficulty"] == difficulty]
        if diff_results:
            diff_correct = sum(1 for r in diff_results if r["evaluation"]["likely_correct"])
            print(f"  {difficulty.upper():8}: {diff_correct}/{len(diff_results)}")

    print("""
THE CHAIN-OF-THOUGHT PATTERN:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  Question: "A store has 20% off. Item is $85, you have     │
│            a $10 coupon applied after discount. Total?"     │
│                                                             │
│  Step 1: Identify what we need                             │
│          → Final price after discount and coupon            │
│                                                             │
│  Step 2: List given information                            │
│          → Original price: $85                              │
│          → Discount: 20%                                    │
│          → Coupon: $10 (applied after discount)            │
│                                                             │
│  Step 3: Calculate discount                                │
│          → 20% of $85 = $17                                │
│          → Price after discount: $85 - $17 = $68           │
│                                                             │
│  Step 4: Apply coupon                                       │
│          → $68 - $10 = $58                                  │
│                                                             │
│  Answer: $58 ✓                                             │
│                                                             │
└─────────────────────────────────────────────────────────────┘

WHY THIS WORKS:

1. FORCED DECOMPOSITION
   Breaking problems into steps prevents skipping logic.

2. ERROR VISIBILITY
   When a step is wrong, we can see exactly where.

3. SELF-CORRECTION
   The model can catch its own mistakes mid-reasoning.

4. VERIFIABILITY
   Users can check each step, building trust.

COMPARISON TO DIRECT ANSWER:

| Aspect          | Direct    | Chain-of-Thought |
|-----------------|-----------|------------------|
| Speed           | Faster    | Slower           |
| Accuracy        | Variable  | Higher           |
| Transparency    | Low       | High             |
| Debugging       | Hard      | Easy             |
| Complex Tasks   | Struggles | Handles well     |

THE KEY INSIGHT:
"Let's think step by step" isn't just a prompt trick.
It changes HOW the model processes the problem.

→ Next: Run self_consistency.py to see voting across multiple reasoning paths
""")

    # Save results
    with open("results/chain_of_thought_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/chain_of_thought_results.json")

    return results


if __name__ == "__main__":
    demonstrate_chain_of_thought()