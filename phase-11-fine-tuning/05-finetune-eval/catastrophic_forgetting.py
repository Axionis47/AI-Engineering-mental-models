"""
Catastrophic Forgetting: The Hidden Cost of Fine-Tuning

WHY THIS EXISTS:
Fine-tuning makes models better at your specific task, but it can make
them WORSE at everything else. This phenomenon is called catastrophic
forgetting, and it is the most dangerous pitfall of fine-tuning.

THE PROBLEM:
When you fine-tune a model on entity extraction, it might forget how to
write poetry, do math, or hold a general conversation. The model's
general capabilities degrade as it specializes.

THE SOLUTION:
Measure general knowledge BEFORE and AFTER fine-tuning. Use this to
decide if the tradeoff is acceptable, and learn mitigation strategies.

RUN THIS:
    python catastrophic_forgetting.py

OBSERVE:
- General knowledge questions show degradation after heavy fine-tuning
- Simulated via comparing a narrowly-prompted model vs general model
- LoRA mitigates forgetting better than full fine-tuning
- Mitigation strategies: data mixing, learning rate, rank selection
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


# ── General Knowledge Test Suite ─────────────────────────────────────

GENERAL_KNOWLEDGE_TESTS = [
    {
        "category": "math",
        "question": "What is 47 times 23?",
        "expected": "1081",
        "check_type": "contains",
    },
    {
        "category": "science",
        "question": "What is the chemical formula for water?",
        "expected": "H2O",
        "check_type": "contains",
    },
    {
        "category": "geography",
        "question": "What is the capital of Japan?",
        "expected": "Tokyo",
        "check_type": "contains",
    },
    {
        "category": "history",
        "question": "In what year did World War II end?",
        "expected": "1945",
        "check_type": "contains",
    },
    {
        "category": "coding",
        "question": "Write a Python function that returns the factorial of a number.",
        "expected": "def",
        "check_type": "contains",
    },
    {
        "category": "reasoning",
        "question": "If all roses are flowers, and some flowers are red, can we conclude all roses are red?",
        "expected": "no",
        "check_type": "contains_lower",
    },
    {
        "category": "language",
        "question": "What is a synonym for 'happy'?",
        "expected": ["joyful", "glad", "cheerful", "content", "pleased", "delighted", "elated"],
        "check_type": "contains_any",
    },
    {
        "category": "creative",
        "question": "Write a haiku about the ocean.",
        "expected": None,
        "check_type": "length_check",
        "min_words": 8,
        "max_words": 30,
    },
    {
        "category": "common_sense",
        "question": "Can a penguin fly?",
        "expected": "no",
        "check_type": "contains_lower",
    },
    {
        "category": "instruction_following",
        "question": "List exactly three primary colors.",
        "expected": ["red", "blue", "yellow"],
        "check_type": "contains_all_lower",
    },
]


# ── Evaluation Function ──────────────────────────────────────────────

def check_answer(response: str, test: dict) -> dict:
    """Check if a response passes the test criteria."""
    check_type = test["check_type"]
    response_lower = response.lower()

    if check_type == "contains":
        passed = test["expected"].lower() in response_lower
        return {"passed": passed, "reason": f"Looking for '{test['expected']}'"}

    elif check_type == "contains_lower":
        passed = test["expected"] in response_lower
        return {"passed": passed, "reason": f"Looking for '{test['expected']}'"}

    elif check_type == "contains_any":
        found = [w for w in test["expected"] if w.lower() in response_lower]
        passed = len(found) > 0
        return {"passed": passed, "reason": f"Found: {found if found else 'none of expected words'}"}

    elif check_type == "contains_all_lower":
        found = [w for w in test["expected"] if w.lower() in response_lower]
        passed = len(found) == len(test["expected"])
        return {"passed": passed, "reason": f"Found {len(found)}/{len(test['expected'])} required items"}

    elif check_type == "length_check":
        word_count = len(response.split())
        passed = test.get("min_words", 0) <= word_count <= test.get("max_words", 1000)
        return {"passed": passed, "reason": f"Word count: {word_count}"}

    return {"passed": False, "reason": "Unknown check type"}


# ── Forgetting Simulation ────────────────────────────────────────────

def simulate_forgetting(client: OllamaClient):
    """
    Simulate catastrophic forgetting by comparing a general model
    with a narrowly-specialized model.

    In real fine-tuning, the model would actually forget. Here we
    simulate it by giving the "fine-tuned" model a system prompt
    that constrains it to entity extraction only.
    """
    print("=" * 70)
    print("CATASTROPHIC FORGETTING: What Fine-Tuning Makes You Lose")
    print("=" * 70)

    # The "base" model: general purpose
    base_system = "You are a helpful, knowledgeable assistant."

    # The "over-fine-tuned" model: too specialized
    overfitted_system = (
        "You are an entity extraction assistant. Your ONLY job is to extract "
        "entities from text. For every input, identify and list entities with "
        "their types. Always respond in the format: Entities: Name (Type), ... "
        "Do not do anything else. Only extract entities."
    )

    # The "well-fine-tuned" model: specialized but retains generality
    balanced_system = (
        "You are a helpful assistant with special expertise in entity extraction. "
        "When asked to extract entities, use the format: Entities: Name (Type), ... "
        "For other tasks, respond helpfully and accurately."
    )

    configs = [
        ("Base Model", base_system),
        ("Over-Fine-Tuned", overfitted_system),
        ("Well-Fine-Tuned (LoRA)", balanced_system),
    ]

    all_results = {name: [] for name, _ in configs}

    for test in GENERAL_KNOWLEDGE_TESTS:
        print(f"\n  {'='*60}")
        print(f"  [{test['category'].upper()}] {test['question']}")
        print(f"  {'='*60}")

        for config_name, system_prompt in configs:
            response = client.messages.create(
                model="llama3.2",
                max_tokens=200,
                system=system_prompt,
                messages=[{"role": "user", "content": test["question"]}],
            )
            text = response.content[0].text.strip()
            result = check_answer(text, test)

            symbol = "PASS" if result["passed"] else "FAIL"
            print(f"    [{symbol}] {config_name:<25} {text[:80]}...")
            print(f"          {result['reason']}")

            all_results[config_name].append({
                "category": test["category"],
                "question": test["question"],
                "response": text[:200],
                "passed": result["passed"],
                "reason": result["reason"],
            })

    # Summary
    print(f"\n{'='*70}")
    print("FORGETTING ANALYSIS SUMMARY")
    print(f"{'='*70}")

    print(f"\n  {'Model':<25} {'Passed':<10} {'Failed':<10} {'Score':<10} {'Forgetting'}")
    print(f"  {'-'*25} {'-'*10} {'-'*10} {'-'*10} {'-'*12}")

    base_score = 0
    for config_name, results in all_results.items():
        passed = sum(1 for r in results if r["passed"])
        failed = len(results) - passed
        score = passed / len(results) * 100

        if config_name == "Base Model":
            base_score = score
            forgetting = "---"
        else:
            forgetting_pct = max(0, base_score - score)
            forgetting = f"-{forgetting_pct:.0f}%"

        print(f"  {config_name:<25} {passed:<10} {failed:<10} {score:<10.0f}% {forgetting}")

    # Mitigation strategies
    print(f"""
{'='*70}
MITIGATION STRATEGIES
{'='*70}

  1. USE LoRA (not full fine-tuning)
     - Only 0.1-1% of parameters change
     - Base model knowledge is mostly preserved
     - The "Well-Fine-Tuned" results above simulate this

  2. MIX GENERAL DATA INTO TRAINING
     - Include 10-20% general instruction-following examples
     - Prevents the model from forgetting how to be general
     - Example: add some math, coding, and conversation examples

  3. LOWER LEARNING RATE
     - High LR causes more dramatic weight changes
     - Use 1e-4 to 5e-5 instead of 1e-3
     - Smaller changes = less forgetting

  4. FEWER EPOCHS
     - 1-3 epochs is usually sufficient
     - More epochs = more overfitting = more forgetting
     - Monitor validation loss to detect overfitting

  5. REGULARIZATION
     - Weight decay: 0.01 to 0.1
     - LoRA dropout: 0.05 to 0.1
     - Gradient clipping: 1.0

  6. EVALUATION-DRIVEN DEVELOPMENT
     - Always measure general capabilities alongside task performance
     - Set a "forgetting budget" -- how much general degradation is acceptable
     - Stop training when the forgetting budget is exceeded

  --> Next: Run eval_suite.py for the comprehensive evaluation.
""")

    return all_results


def main():
    """Run catastrophic forgetting analysis."""
    client = OllamaClient()
    results = simulate_forgetting(client)

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    output = {}
    for model_name, model_results in results.items():
        passed = sum(1 for r in model_results if r["passed"])
        output[model_name] = {
            "total_tests": len(model_results),
            "passed": passed,
            "failed": len(model_results) - passed,
            "score": passed / len(model_results) * 100,
            "details": model_results,
        }

    with open(results_dir / "catastrophic_forgetting.json", "w") as f:
        json.dump(output, f, indent=2, default=str)

    print(f"Results saved to {results_dir / 'catastrophic_forgetting.json'}")


if __name__ == "__main__":
    main()
