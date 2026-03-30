"""
Zero-Shot Prompting: Direct Questions to Claude

WHY THIS EXISTS:
Zero-shot is the simplest prompting strategy - just ask the question.
This establishes our baseline before showing improvements.

WHAT IT DEMONSTRATES:
- How to call Claude's API
- What happens with minimal prompting
- Where zero-shot succeeds and fails

RUN THIS:
    python zero_shot.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Simple questions work well
- Complex reasoning often fails
- No examples = model uses training knowledge only
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
import json
from dotenv import load_dotenv
from typing import Dict, List

# Load environment variables
load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

def zero_shot_query(client: OllamaClient, question: str, max_tokens: int = 500) -> str:
    """
    Send a zero-shot query to Claude.

    Zero-shot = No examples, no special formatting, just the question.
    """
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=max_tokens,
        messages=[
            {"role": "user", "content": question}
        ]
    )
    return message.content[0].text


def run_zero_shot_experiments():
    """
    Test zero-shot prompting on various question types.
    """
    print("=" * 60)
    print("ZERO-SHOT PROMPTING: Direct Questions to Claude")
    print("=" * 60)
    print()

    client = get_client()

    # Test cases: different types of questions
    test_cases = [
        # Simple factual (should work well)
        {
            "category": "Simple Factual",
            "question": "What is the capital of France?",
            "expected_behavior": "Should answer correctly - simple fact"
        },
        # Arithmetic (might fail on complex)
        {
            "category": "Simple Math",
            "question": "What is 25 * 17?",
            "expected_behavior": "Should work - simple multiplication"
        },
        {
            "category": "Complex Math",
            "question": "What is 847 * 293?",
            "expected_behavior": "May fail - larger numbers without thinking steps"
        },
        # Reasoning (benefits from CoT)
        {
            "category": "Multi-step Reasoning",
            "question": "If all roses are flowers and some flowers fade quickly, can we conclude that some roses fade quickly?",
            "expected_behavior": "May give wrong answer without structured thinking"
        },
        # Word problem
        {
            "category": "Word Problem",
            "question": "A farmer has 17 sheep. All but 9 die. How many sheep are left?",
            "expected_behavior": "Classic trick question - may fail without careful reading"
        },
        # Format specification
        {
            "category": "Format Request",
            "question": "List 3 benefits of exercise",
            "expected_behavior": "Should work - clear task"
        },
        # Ambiguous
        {
            "category": "Ambiguous",
            "question": "What's the best programming language?",
            "expected_behavior": "No clear answer - see how model handles ambiguity"
        },
        # Multi-step task
        {
            "category": "Multi-step Task",
            "question": "I have a list: [3, 1, 4, 1, 5, 9, 2, 6]. Sort it, then find the median, then tell me if the median is prime.",
            "expected_behavior": "Multiple steps - may miss steps or make errors"
        },
    ]

    results = []

    for test in test_cases:
        print(f"Category: {test['category']}")
        print(f"Question: {test['question']}")
        print(f"Expected: {test['expected_behavior']}")
        print("-" * 40)

        try:
            response = zero_shot_query(client, test["question"])
            print(f"Response: {response[:300]}{'...' if len(response) > 300 else ''}")
        except Exception as e:
            response = f"ERROR: {str(e)}"
            print(f"Error: {e}")

        results.append({
            "category": test["category"],
            "question": test["question"],
            "response": response,
            "expected_behavior": test["expected_behavior"]
        })

        print()
        print()

    # Summary
    print("=" * 60)
    print("ZERO-SHOT ANALYSIS")
    print("=" * 60)
    print("""
WHAT WE OBSERVED:

1. SIMPLE FACTS: Work well
   - Model has memorized vast knowledge
   - Direct questions get direct answers

2. ARITHMETIC: Mixed results
   - Simple math: usually correct
   - Complex calculations: may fail
   - Why? No "scratch paper" for working

3. REASONING: Often incomplete
   - Without examples, model may miss subtleties
   - Trick questions often catch it

4. AMBIGUOUS QUESTIONS: Model guesses
   - No guidance on how to handle ambiguity
   - Response quality varies

LIMITATIONS OF ZERO-SHOT:

- No format guidance → inconsistent output structure
- No reasoning steps → errors on complex problems
- No examples → model relies only on training patterns
- No context → can't adapt to specific use cases

→ Next: Run few_shot.py to see how examples improve this
""")

    # Save results
    with open("results/zero_shot_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/zero_shot_results.json")

    return results


if __name__ == "__main__":
    run_zero_shot_experiments()