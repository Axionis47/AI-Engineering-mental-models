"""
Chain of Thought (CoT) Prompting: Explicit Reasoning Steps

WHY THIS EXISTS:
Chain of Thought prompting asks the model to "show its work."
This dramatically improves performance on reasoning tasks.

THE KEY INSIGHT:
When you ask the model to reason step-by-step, it:
1. Breaks complex problems into manageable parts
2. Catches errors by verifying each step
3. Uses its "working memory" (context) for intermediate results
4. Produces more reliable answers

RUN THIS:
    python chain_of_thought.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Same questions that failed with zero-shot now succeed
- You can see WHERE the model's reasoning happens
- Trade-off: more tokens, but much more accurate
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

def zero_shot_query(client: OllamaClient, question: str) -> str:
    """Standard zero-shot query for comparison."""
    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        messages=[{"role": "user", "content": question}]
    )
    return message.content[0].text


def chain_of_thought_query(client: OllamaClient, question: str) -> str:
    """
    Chain of Thought query - asks model to reason step by step.

    The magic phrase: "Let's think step by step"
    """
    cot_prompt = f"""{question}

Let's think through this step by step:"""

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1500,
        messages=[{"role": "user", "content": cot_prompt}]
    )
    return message.content[0].text


def structured_cot_query(client: OllamaClient, question: str) -> str:
    """
    More structured CoT with explicit reasoning format.
    """
    structured_prompt = f"""Question: {question}

Please solve this by following these steps:
1. First, identify what we're asked to find
2. List the relevant information given
3. Work through the logic step by step
4. Check your answer
5. Provide the final answer

Begin:"""

    message = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1500,
        messages=[{"role": "user", "content": structured_prompt}]
    )
    return message.content[0].text


def run_cot_experiments():
    """
    Compare zero-shot vs chain-of-thought on reasoning tasks.
    """
    print("=" * 60)
    print("CHAIN OF THOUGHT: Explicit Reasoning Steps")
    print("=" * 60)
    print()

    client = get_client()

    # Test cases that benefit from step-by-step reasoning
    reasoning_tests = [
        {
            "name": "Multi-step Math",
            "question": "A store sells apples for $2 each. If I buy 7 apples and pay with a $20 bill, how much change do I get?",
            "difficulty": "Medium"
        },
        {
            "name": "Logic Puzzle",
            "question": "If all Bloops are Razzies and all Razzies are Lazzies, are all Bloops definitely Lazzies?",
            "difficulty": "Medium"
        },
        {
            "name": "Word Problem (Tricky)",
            "question": "A farmer has 17 sheep. All but 9 die. How many sheep are left?",
            "difficulty": "Tricky"
        },
        {
            "name": "Sequential Reasoning",
            "question": "John is taller than Mary. Mary is taller than Sue. Sue is taller than Bob. Is John taller than Bob?",
            "difficulty": "Medium"
        },
        {
            "name": "Mathematical Reasoning",
            "question": "I have a list of numbers: [3, 7, 2, 9, 4]. What is the average of the numbers that are greater than 4?",
            "difficulty": "Medium-Hard"
        },
        {
            "name": "Counterfactual",
            "question": "If yesterday was Wednesday, what day will it be 3 days from now?",
            "difficulty": "Easy-Medium"
        }
    ]

    results = []

    for test in reasoning_tests:
        print(f"\n{'='*60}")
        print(f"TEST: {test['name']} (Difficulty: {test['difficulty']})")
        print(f"Question: {test['question']}")
        print("=" * 60)

        # Zero-shot response
        print("\n[ZERO-SHOT RESPONSE]")
        print("-" * 40)
        try:
            zero_shot = zero_shot_query(client, test["question"])
            print(zero_shot[:500])
        except Exception as e:
            zero_shot = f"ERROR: {e}"
            print(zero_shot)

        # Chain of Thought response
        print("\n[CHAIN OF THOUGHT RESPONSE]")
        print("-" * 40)
        try:
            cot = chain_of_thought_query(client, test["question"])
            print(cot[:800])
        except Exception as e:
            cot = f"ERROR: {e}"
            print(cot)

        results.append({
            "name": test["name"],
            "question": test["question"],
            "zero_shot": zero_shot,
            "chain_of_thought": cot
        })

    # Demonstrate structured CoT on a complex problem
    print("\n" + "=" * 60)
    print("STRUCTURED CHAIN OF THOUGHT")
    print("=" * 60)

    complex_problem = """
    A train leaves Station A at 9:00 AM traveling at 60 mph toward Station B.
    Another train leaves Station B at 10:00 AM traveling at 80 mph toward Station A.
    The stations are 280 miles apart.
    At what time do the trains meet?
    """

    print(f"\nComplex Problem: {complex_problem.strip()}")
    print("\n[STRUCTURED COT RESPONSE]")
    print("-" * 40)

    try:
        structured = structured_cot_query(client, complex_problem)
        print(structured)
    except Exception as e:
        print(f"ERROR: {e}")

    # Analysis
    print("\n" + "=" * 60)
    print("CHAIN OF THOUGHT ANALYSIS")
    print("=" * 60)
    print("""
WHY CHAIN OF THOUGHT WORKS:

1. WORKING MEMORY
   - LLMs have no "scratch pad" for intermediate calculations
   - CoT creates working memory in the context itself
   - Each step's output becomes input for the next

2. ERROR DETECTION
   - Explicit steps let the model "see" its reasoning
   - Mistakes become visible and can be corrected
   - Self-consistency improves

3. DECOMPOSITION
   - Complex problems break into simple sub-problems
   - Each sub-problem is within the model's capability
   - Combine solutions for final answer

THE MECHANISM (Why It Works Internally):

```
Without CoT:
  Question → [Black Box] → Answer
  (Model must do everything in one forward pass)

With CoT:
  Question → Step 1 → Step 2 → Step 3 → Answer
  (Each step has its own forward pass, using previous steps as context)
```

The model literally gets more "thinking time" because:
- More tokens = more transformer layers processing
- Previous steps in context = more information to attend to

WHEN TO USE COT:

✅ USE COT FOR:
- Multi-step calculations
- Logic puzzles
- Causal reasoning
- Counterfactual questions
- Any problem requiring intermediate steps

❌ DON'T NEED COT FOR:
- Simple factual questions
- Single-step tasks
- Pattern matching (few-shot is better)
- Format conversion

COT VARIATIONS:

1. "Let's think step by step" (Simple CoT)
2. Structured format (Explicit steps)
3. Self-consistency (Generate multiple CoT, vote)
4. Tree of Thought (Explore multiple paths)

IMPLICATIONS FOR AGENTS:

Chain of Thought is WHY agentic reasoning works:
- Planning = CoT about future actions
- Tool selection = CoT about which tool fits
- Error recovery = CoT about what went wrong
- Memory retrieval = CoT about what's relevant

When you see an agent "thinking," it's doing Chain of Thought.

→ Next: Check results/comparison.md for the full analysis
""")

    # Save results
    with open("results/cot_results.json", "w") as f:
        json.dump({
            "reasoning_tests": results,
            "complex_problem": {
                "question": complex_problem.strip(),
                "structured_response": structured if 'structured' in dir() else None
            }
        }, f, indent=2)

    print("\nResults saved to results/cot_results.json")


if __name__ == "__main__":
    run_cot_experiments()