"""
Approach Selector: Interactive Decision Tool

WHY THIS EXISTS:
The three main approaches — prompt engineering, RAG, and fine-tuning —
are not a hierarchy. They solve different problems. Choosing wrong
wastes weeks or months. This tool asks the right questions and
recommends the right approach.

THE SOLUTION:
- Ask structured questions about the problem
- Score each approach against the answers
- Recommend with reasoning

RUN THIS:
    python3 approach_selector.py

OBSERVE:
- How different problem characteristics lead to different recommendations
- Why RAG is the default for most problems
- When fine-tuning is actually justified
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient


# ============================================================
# APPROACH DEFINITIONS
# ============================================================

APPROACHES = {
    "prompt_engineering": {
        "name": "Prompt Engineering",
        "description": "Craft better prompts for the base model",
        "setup_time": "Minutes to hours",
        "maintenance": "Low",
        "cost_per_call": "Low",
        "best_for": "Well-defined tasks where the model already has the knowledge",
    },
    "rag": {
        "name": "Retrieval-Augmented Generation (RAG)",
        "description": "Retrieve relevant documents and feed them to the model",
        "setup_time": "Days to weeks",
        "maintenance": "Medium",
        "cost_per_call": "Medium (embedding + retrieval + generation)",
        "best_for": "Custom or dynamic knowledge that changes over time",
    },
    "fine_tuning": {
        "name": "Fine-Tuning (LoRA/SFT)",
        "description": "Train the model on your specific data",
        "setup_time": "Weeks to months",
        "maintenance": "High (retraining needed)",
        "cost_per_call": "Low (after training investment)",
        "best_for": "Custom behavior, tone, or format that prompting can't achieve",
    },
}


# ============================================================
# DECISION SCENARIOS
# ============================================================

SCENARIOS = [
    {
        "name": "Customer Support Bot",
        "description": "Answer questions about your product using internal docs",
        "needs_custom_knowledge": True,
        "knowledge_changes_often": True,
        "needs_custom_behavior": False,
        "data_volume": "medium",
        "latency_sensitive": True,
        "expected_approach": "rag",
    },
    {
        "name": "Code Review Assistant",
        "description": "Review pull requests in your company's coding style",
        "needs_custom_knowledge": False,
        "knowledge_changes_often": False,
        "needs_custom_behavior": True,
        "data_volume": "large",
        "latency_sensitive": False,
        "expected_approach": "fine_tuning",
    },
    {
        "name": "Email Summarizer",
        "description": "Summarize long email threads into bullet points",
        "needs_custom_knowledge": False,
        "knowledge_changes_often": False,
        "needs_custom_behavior": False,
        "data_volume": "small",
        "latency_sensitive": True,
        "expected_approach": "prompt_engineering",
    },
    {
        "name": "Legal Document Analyzer",
        "description": "Extract clauses from contracts using your firm's legal database",
        "needs_custom_knowledge": True,
        "knowledge_changes_often": False,
        "needs_custom_behavior": True,
        "data_volume": "large",
        "latency_sensitive": False,
        "expected_approach": "rag",  # RAG first, fine-tune later if needed
    },
    {
        "name": "Meeting Notes Generator",
        "description": "Turn transcripts into structured notes in your team's format",
        "needs_custom_knowledge": False,
        "knowledge_changes_often": False,
        "needs_custom_behavior": True,
        "data_volume": "small",
        "latency_sensitive": True,
        "expected_approach": "prompt_engineering",  # Few-shot prompting with format examples
    },
]


def score_approaches(scenario: dict) -> dict:
    """
    Score each approach for a given scenario.

    The scoring logic encodes the decision framework:
    - Custom knowledge that changes → RAG
    - Custom behavior with lots of data → Fine-tuning
    - Simple, well-defined tasks → Prompt engineering
    """
    scores = {"prompt_engineering": 50, "rag": 50, "fine_tuning": 50}
    reasoning = {"prompt_engineering": [], "rag": [], "fine_tuning": []}

    # Custom knowledge is the strongest signal for RAG
    if scenario["needs_custom_knowledge"]:
        scores["rag"] += 30
        scores["prompt_engineering"] -= 20
        reasoning["rag"].append("Needs custom knowledge → RAG provides it at query time")
        reasoning["prompt_engineering"].append("Custom knowledge can't fit in a prompt reliably")
    else:
        scores["prompt_engineering"] += 15
        reasoning["prompt_engineering"].append("No custom knowledge needed → base model suffices")

    # Knowledge freshness strongly favors RAG
    if scenario["knowledge_changes_often"]:
        scores["rag"] += 20
        scores["fine_tuning"] -= 25
        reasoning["rag"].append("Knowledge changes often → RAG stays current without retraining")
        reasoning["fine_tuning"].append("Would need constant retraining to stay current")

    # Custom behavior favors fine-tuning (but prompting can often handle it)
    if scenario["needs_custom_behavior"]:
        scores["fine_tuning"] += 20
        scores["prompt_engineering"] += 5  # Few-shot can sometimes handle this
        reasoning["fine_tuning"].append("Custom behavior → fine-tuning bakes it into the model")
        reasoning["prompt_engineering"].append("Few-shot examples might capture the behavior")

    # Data volume affects fine-tuning viability
    if scenario["data_volume"] == "large":
        scores["fine_tuning"] += 10
        reasoning["fine_tuning"].append("Large data volume supports effective fine-tuning")
    elif scenario["data_volume"] == "small":
        scores["fine_tuning"] -= 15
        reasoning["fine_tuning"].append("Small data volume → fine-tuning may overfit")

    # Latency favors prompt engineering (no retrieval step)
    if scenario["latency_sensitive"]:
        scores["prompt_engineering"] += 10
        scores["rag"] -= 5
        reasoning["prompt_engineering"].append("Latency-sensitive → no retrieval overhead")
        reasoning["rag"].append("Retrieval adds latency (embedding + search + re-ranking)")

    return {"scores": scores, "reasoning": reasoning}


def recommend(scores: dict) -> str:
    """Pick the highest-scoring approach."""
    return max(scores["scores"], key=scores["scores"].get)


def demonstrate_approach_selector():
    """Run the selector on all scenarios and show recommendations."""
    print("=" * 60)
    print("APPROACH SELECTOR: Which Approach Fits Your Problem?")
    print("=" * 60)
    print()
    print("We'll analyze 5 different scenarios and recommend the best")
    print("approach for each: Prompt Engineering, RAG, or Fine-Tuning.")
    print()

    results = []
    correct = 0

    for scenario in SCENARIOS:
        print("-" * 50)
        print(f"SCENARIO: {scenario['name']}")
        print(f"  {scenario['description']}")
        print()

        scored = score_approaches(scenario)
        recommendation = recommend(scored)
        match = recommendation == scenario["expected_approach"]
        if match:
            correct += 1

        print(f"  Scores:")
        for approach, score in sorted(
            scored["scores"].items(), key=lambda x: x[1], reverse=True
        ):
            marker = " ← RECOMMENDED" if approach == recommendation else ""
            print(f"    {APPROACHES[approach]['name']:>30}: {score}/100{marker}")

        print()
        print(f"  Recommendation: {APPROACHES[recommendation]['name']}")
        print(f"  Expected:       {APPROACHES[scenario['expected_approach']]['name']}")
        print(f"  Match: {'✅' if match else '❌'}")
        print()

        # Show top reasoning
        print(f"  Why {APPROACHES[recommendation]['name']}?")
        for reason in scored["reasoning"][recommendation]:
            print(f"    • {reason}")
        print()

        results.append({
            "scenario": scenario["name"],
            "description": scenario["description"],
            "scores": scored["scores"],
            "recommendation": APPROACHES[recommendation]["name"],
            "expected": APPROACHES[scenario["expected_approach"]]["name"],
            "match": match,
            "reasoning": scored["reasoning"][recommendation],
        })

    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"  Correct recommendations: {correct}/{len(SCENARIOS)}")
    print()
    print("KEY INSIGHT:")
    print("  Most problems start with prompt engineering.")
    print("  Add RAG when you need custom or dynamic knowledge.")
    print("  Fine-tune only when you need fundamentally different behavior")
    print("  AND have enough data to train on.")
    print()
    print("THE GOLDEN RULE:")
    print("  Always try the simpler approach first. You'll be surprised")
    print("  how often it's good enough.")

    # Save results
    output = {"scenarios": results, "accuracy": correct / len(SCENARIOS)}
    Path("results").mkdir(exist_ok=True)
    with open("results/approach_selector_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to results/approach_selector_results.json")


if __name__ == "__main__":
    demonstrate_approach_selector()
