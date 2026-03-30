"""
Few-Shot Prompting: Learning from Examples

WHY THIS EXISTS:
Few-shot prompting provides examples to guide the model's behavior.
It's like showing someone how to do something before asking them to do it.

WHAT IT DEMONSTRATES:
- How examples shape output format
- How examples improve consistency
- The power of in-context learning

RUN THIS:
    python few_shot.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Same questions, dramatically better format consistency
- Model learns patterns from examples
- Trade-off: examples use context window space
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

# Load environment variables
load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

def few_shot_query(
    client: OllamaClient,
    examples: list,
    question: str,
    system_prompt: str = None,
    max_tokens: int = 500
) -> str:
    """
    Send a few-shot query with examples.

    Examples format: [{"question": "...", "answer": "..."}, ...]
    """
    # Build the prompt with examples
    prompt_parts = []

    if examples:
        prompt_parts.append("Here are some examples:\n")
        for i, ex in enumerate(examples, 1):
            prompt_parts.append(f"Example {i}:")
            prompt_parts.append(f"Question: {ex['question']}")
            prompt_parts.append(f"Answer: {ex['answer']}")
            prompt_parts.append("")

        prompt_parts.append("Now answer this question in the same format:")

    prompt_parts.append(f"Question: {question}")
    prompt_parts.append("Answer:")

    full_prompt = "\n".join(prompt_parts)

    messages = [{"role": "user", "content": full_prompt}]

    kwargs = {
        "model": "claude-sonnet-4-20250514",
        "max_tokens": max_tokens,
        "messages": messages
    }

    if system_prompt:
        kwargs["system"] = system_prompt

    message = client.messages.create(**kwargs)
    return message.content[0].text


def run_few_shot_experiments():
    """
    Demonstrate few-shot prompting with various examples.
    """
    print("=" * 60)
    print("FEW-SHOT PROMPTING: Learning from Examples")
    print("=" * 60)
    print()

    client = get_client()

    # =========================================================================
    # Experiment 1: Structured Output Format
    # =========================================================================
    print("EXPERIMENT 1: Consistent Output Format")
    print("-" * 50)
    print()

    format_examples = [
        {
            "question": "What is photosynthesis?",
            "answer": """DEFINITION: Process by which plants convert sunlight to energy
KEY POINTS:
- Uses sunlight, water, and CO2
- Produces glucose and oxygen
- Occurs in chloroplasts
SUMMARY: Plants make food from sunlight."""
        },
        {
            "question": "What is gravity?",
            "answer": """DEFINITION: Force of attraction between objects with mass
KEY POINTS:
- Proportional to mass
- Inversely proportional to distance squared
- Responsible for planetary orbits
SUMMARY: Mass attracts mass."""
        }
    ]

    test_questions = [
        "What is machine learning?",
        "What is democracy?"
    ]

    print("Examples provided to show desired format:")
    for ex in format_examples:
        print(f"  Q: {ex['question']}")
        print(f"  A: [structured format with DEFINITION, KEY POINTS, SUMMARY]")
    print()

    for question in test_questions:
        print(f"Question: {question}")
        response = few_shot_query(client, format_examples, question)
        print(f"Response:\n{response}")
        print()

    # =========================================================================
    # Experiment 2: Classification Task
    # =========================================================================
    print()
    print("EXPERIMENT 2: Classification with Examples")
    print("-" * 50)
    print()

    sentiment_examples = [
        {
            "question": "Review: 'This product exceeded all my expectations! Amazing quality.'",
            "answer": "SENTIMENT: Positive\nCONFIDENCE: High\nKEY_WORDS: exceeded, expectations, amazing"
        },
        {
            "question": "Review: 'Worst purchase ever. Broke after one day.'",
            "answer": "SENTIMENT: Negative\nCONFIDENCE: High\nKEY_WORDS: worst, broke"
        },
        {
            "question": "Review: 'It's okay. Does what it says but nothing special.'",
            "answer": "SENTIMENT: Neutral\nCONFIDENCE: Medium\nKEY_WORDS: okay, nothing special"
        }
    ]

    test_reviews = [
        "Review: 'Absolutely love it! Best thing I've bought this year.'",
        "Review: 'Meh. It works I guess. Not sure I'd buy it again.'",
        "Review: 'Complete waste of money. Customer service was terrible too.'"
    ]

    print("Examples show classification format:")
    for ex in sentiment_examples[:2]:
        print(f"  Input: {ex['question'][:50]}...")
        print(f"  Output: {ex['answer'].split(chr(10))[0]}")
    print()

    for review in test_reviews:
        print(f"Input: {review}")
        response = few_shot_query(client, sentiment_examples, review)
        print(f"Output:\n{response}")
        print()

    # =========================================================================
    # Experiment 3: Math with Step Format
    # =========================================================================
    print()
    print("EXPERIMENT 3: Math with Structured Steps")
    print("-" * 50)
    print()

    math_examples = [
        {
            "question": "Calculate: 15 * 7",
            "answer": """STEPS:
1. Break down: 15 * 7 = (10 * 7) + (5 * 7)
2. Calculate: 10 * 7 = 70
3. Calculate: 5 * 7 = 35
4. Add: 70 + 35 = 105
ANSWER: 105"""
        },
        {
            "question": "Calculate: 23 + 47",
            "answer": """STEPS:
1. Add ones: 3 + 7 = 10 (carry 1)
2. Add tens: 2 + 4 + 1 = 7
3. Combine: 70
ANSWER: 70"""
        }
    ]

    test_math = [
        "Calculate: 34 * 6",
        "Calculate: 156 + 89"
    ]

    print("Examples show step-by-step format for math:")
    print()

    for question in test_math:
        print(f"Question: {question}")
        response = few_shot_query(client, math_examples, question)
        print(f"Response:\n{response}")
        print()

    # =========================================================================
    # Analysis
    # =========================================================================
    print()
    print("=" * 60)
    print("FEW-SHOT ANALYSIS")
    print("=" * 60)
    print("""
WHAT FEW-SHOT ACHIEVES:

1. FORMAT CONSISTENCY
   - Examples teach the exact output structure
   - Model mimics the pattern reliably
   - Great for structured data extraction

2. TASK CLARIFICATION
   - Examples show what "classification" means
   - Removes ambiguity about expected output
   - Different examples = different behavior

3. IN-CONTEXT LEARNING
   - Model learns the pattern without training
   - Adapts to new tasks immediately
   - No fine-tuning required

TRADE-OFFS:

+ Consistent output format
+ Clear task demonstration
+ Works with any task you can exemplify
- Uses context window space
- More examples = better, but diminishing returns
- Examples must be high quality

HOW MANY EXAMPLES?

- 1-2 examples: Basic format guidance
- 3-5 examples: Good pattern learning
- 5-10 examples: Edge case coverage
- 10+ examples: Consider fine-tuning instead

FEW-SHOT vs ZERO-SHOT:

| Aspect          | Zero-Shot | Few-Shot |
|-----------------|-----------|----------|
| Context used    | Minimal   | More     |
| Format control  | Low       | High     |
| Task clarity    | Low       | High     |
| Setup effort    | None      | Some     |
| Consistency     | Variable  | High     |

→ Next: Run chain_of_thought.py to see how reasoning improves further
""")

    # Save results
    results = {
        "experiment_1": {
            "name": "structured_format",
            "examples_count": len(format_examples),
            "test_questions": test_questions
        },
        "experiment_2": {
            "name": "classification",
            "examples_count": len(sentiment_examples),
            "test_reviews": test_reviews
        },
        "experiment_3": {
            "name": "math_steps",
            "examples_count": len(math_examples),
            "test_problems": test_math
        }
    }

    with open("results/few_shot_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/few_shot_results.json")


if __name__ == "__main__":
    run_few_shot_experiments()