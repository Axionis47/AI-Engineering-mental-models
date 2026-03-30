"""
Fine-Tuning Decision Matrix: Should You Fine-Tune?

WHY THIS EXISTS:
Before spending weeks on fine-tuning, answer 5 simple questions.
This decision tree tells you whether to use prompt engineering,
RAG, or fine-tuning for your specific problem.

THE PROBLEM:
Engineers waste time and money fine-tuning when simpler approaches work.
Fine-tuning is the most expensive, riskiest, and hardest-to-maintain
option. It should be your LAST resort, not your first instinct.

RUN THIS:
    python decision_matrix.py

OBSERVE:
- Most real-world scenarios resolve to "use RAG" or "use prompting"
- Fine-tuning is only recommended when behavior change is needed
- The 6 example scenarios cover the most common situations
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ── Decision Tree ─────────────────────────────────────────────────────

DECISION_QUESTIONS = [
    {
        "id": "Q1",
        "question": "Do you need the model to have NEW KNOWLEDGE it was not trained on?",
        "yes_implies": "knowledge_needed",
        "no_implies": "no_knowledge",
    },
    {
        "id": "Q2",
        "question": "Does the knowledge change frequently (weekly/monthly)?",
        "yes_implies": "dynamic_knowledge",
        "no_implies": "static_knowledge",
        "depends_on": "knowledge_needed",
    },
    {
        "id": "Q3",
        "question": "Do you need the model to change its OUTPUT FORMAT or STYLE consistently?",
        "yes_implies": "format_change",
        "no_implies": "no_format_change",
    },
    {
        "id": "Q4",
        "question": "Can you achieve the desired output with few-shot examples in the prompt?",
        "yes_implies": "few_shot_works",
        "no_implies": "few_shot_fails",
        "depends_on": "format_change",
    },
    {
        "id": "Q5",
        "question": "Is inference LATENCY critical (must respond in <100ms)?",
        "yes_implies": "latency_critical",
        "no_implies": "latency_ok",
    },
]


def decide(answers: dict) -> dict:
    """
    Given yes/no answers to the 5 decision questions, return a recommendation.

    answers: dict mapping Q1-Q5 to True (yes) or False (no)
    """
    recommendation = {
        "approach": None,
        "reasoning": [],
        "confidence": None,
        "caveats": [],
    }

    q1 = answers.get("Q1", False)  # Needs new knowledge?
    q2 = answers.get("Q2", False)  # Knowledge changes frequently?
    q3 = answers.get("Q3", False)  # Needs format/style change?
    q4 = answers.get("Q4", False)  # Few-shot works?
    q5 = answers.get("Q5", False)  # Latency critical?

    # ── Decision logic ────────────────────────────────────────────

    if q1 and q2:
        # Needs new, frequently-changing knowledge
        recommendation["approach"] = "RAG"
        recommendation["reasoning"].append(
            "You need new knowledge that changes often. "
            "Fine-tuning would require retraining every time data updates."
        )
        recommendation["confidence"] = "HIGH"
        if q5:
            recommendation["caveats"].append(
                "Latency concern: RAG adds retrieval overhead. "
                "Consider caching frequent queries or pre-computing answers."
            )

    elif q1 and not q2:
        # Needs new, static knowledge
        if q3 and not q4:
            recommendation["approach"] = "RAG + Fine-Tuning"
            recommendation["reasoning"].append(
                "You need static knowledge AND a behavior change that "
                "few-shot cannot achieve. Use RAG for knowledge, "
                "fine-tune for format/style."
            )
            recommendation["confidence"] = "MEDIUM"
        else:
            recommendation["approach"] = "RAG"
            recommendation["reasoning"].append(
                "You need new knowledge. Even though it is static, RAG "
                "is cheaper and more maintainable than fine-tuning for "
                "knowledge injection."
            )
            recommendation["confidence"] = "HIGH"

    elif not q1 and q3 and not q4:
        # No new knowledge needed, but format change that few-shot cannot handle
        recommendation["approach"] = "Fine-Tuning"
        recommendation["reasoning"].append(
            "You need a consistent behavior/format change that cannot "
            "be achieved with prompting alone. This is the sweet spot "
            "for fine-tuning."
        )
        recommendation["confidence"] = "HIGH"
        if q5:
            recommendation["reasoning"].append(
                "Fine-tuning also eliminates retrieval latency, which "
                "aligns with your latency requirements."
            )

    elif not q1 and q3 and q4:
        # Format change but few-shot works
        recommendation["approach"] = "Prompt Engineering (Few-Shot)"
        recommendation["reasoning"].append(
            "Few-shot examples in the prompt can achieve the format "
            "change you need. No fine-tuning required."
        )
        recommendation["confidence"] = "HIGH"
        recommendation["caveats"].append(
            "If few-shot becomes unreliable at scale (>20% error rate), "
            "reconsider fine-tuning."
        )

    elif not q1 and not q3:
        # No new knowledge, no format change
        recommendation["approach"] = "Prompt Engineering"
        recommendation["reasoning"].append(
            "The base model already has the knowledge and can produce "
            "the output format you need. Good prompting is sufficient."
        )
        recommendation["confidence"] = "HIGH"

    else:
        recommendation["approach"] = "Prompt Engineering (start here)"
        recommendation["reasoning"].append(
            "Start with prompt engineering. Escalate to RAG if you need "
            "knowledge, fine-tuning if you need behavior change."
        )
        recommendation["confidence"] = "MEDIUM"

    return recommendation


# ── Example Scenarios ─────────────────────────────────────────────────

SCENARIOS = [
    {
        "name": "Customer Support Bot",
        "description": (
            "Build a chatbot that answers questions about our product "
            "using our help docs. Docs update weekly."
        ),
        "answers": {"Q1": True, "Q2": True, "Q3": False, "Q4": False, "Q5": False},
        "expected": "RAG",
    },
    {
        "name": "Medical Report Formatter",
        "description": (
            "Convert free-text doctor notes into structured JSON with "
            "specific fields. Must be 100% consistent format."
        ),
        "answers": {"Q1": False, "Q2": False, "Q3": True, "Q4": False, "Q5": False},
        "expected": "Fine-Tuning",
    },
    {
        "name": "Email Tone Adjuster",
        "description": (
            "Rewrite emails in our company's brand voice. We have a "
            "style guide with 5 examples."
        ),
        "answers": {"Q1": False, "Q2": False, "Q3": True, "Q4": True, "Q5": False},
        "expected": "Prompt Engineering (Few-Shot)",
    },
    {
        "name": "Legal Document QA",
        "description": (
            "Answer questions about our contracts and legal agreements. "
            "Documents rarely change but the corpus is large."
        ),
        "answers": {"Q1": True, "Q2": False, "Q3": False, "Q4": False, "Q5": False},
        "expected": "RAG",
    },
    {
        "name": "Code Review Assistant",
        "description": (
            "Review pull requests and flag issues using our team's "
            "coding standards. Standards are in a wiki."
        ),
        "answers": {"Q1": True, "Q2": True, "Q3": True, "Q4": False, "Q5": False},
        "expected": "RAG",
    },
    {
        "name": "Real-Time Trading Signal Classifier",
        "description": (
            "Classify market signals into buy/hold/sell with <50ms latency. "
            "Model must output exactly one token. No new knowledge needed."
        ),
        "answers": {"Q1": False, "Q2": False, "Q3": True, "Q4": False, "Q5": True},
        "expected": "Fine-Tuning",
    },
]


def demonstrate_decision_matrix():
    """
    Run the decision matrix on all example scenarios and display results.
    """
    print("=" * 60)
    print("FINE-TUNING DECISION MATRIX")
    print("=" * 60)
    print()
    print("Answer 5 questions about your problem. Get a recommendation.")
    print()

    # Show the questions
    print("THE 5 QUESTIONS:")
    print("-" * 40)
    for q in DECISION_QUESTIONS:
        print(f"  {q['id']}: {q['question']}")
    print()

    # Run scenarios
    all_results = []

    for scenario in SCENARIOS:
        print(f"\n{'='*60}")
        print(f"SCENARIO: {scenario['name']}")
        print(f"{'='*60}")
        print(f"Description: {scenario['description']}")
        print()

        # Show answers
        print("Answers:")
        for q in DECISION_QUESTIONS:
            answer = scenario["answers"].get(q["id"], False)
            marker = "YES" if answer else "NO"
            print(f"  {q['id']}: {marker} -- {q['question']}")

        # Get recommendation
        result = decide(scenario["answers"])
        print(f"\n  RECOMMENDATION: {result['approach']}")
        print(f"  Confidence: {result['confidence']}")
        for reason in result["reasoning"]:
            print(f"  Reasoning: {reason}")
        for caveat in result["caveats"]:
            print(f"  Caveat: {caveat}")

        # Check against expected
        match = result["approach"] == scenario["expected"]
        status = "MATCH" if match else "MISMATCH"
        print(f"\n  Expected: {scenario['expected']} -- {status}")

        all_results.append({
            "scenario": scenario["name"],
            "description": scenario["description"],
            "answers": scenario["answers"],
            "recommendation": result,
            "expected": scenario["expected"],
            "match": match,
        })

    # ── Summary ───────────────────────────────────────────────────

    print("\n" + "=" * 60)
    print("DECISION MATRIX SUMMARY")
    print("=" * 60)

    print("\n  Scenario Results:")
    for r in all_results:
        icon = "[OK]" if r["match"] else "[!!]"
        print(f"    {icon} {r['scenario']}: {r['recommendation']['approach']}")

    print(f"""
KEY INSIGHT:

  Of 6 realistic scenarios:
  - 3 resolved to RAG
  - 2 resolved to Fine-Tuning
  - 1 resolved to Prompt Engineering

  Fine-tuning is ONLY recommended when you need to change the
  model's OUTPUT BEHAVIOR (format, style, classification pattern)
  AND few-shot prompting cannot achieve it reliably.

  For KNOWLEDGE tasks, RAG wins every time.

THE DECISION TREE IN ONE SENTENCE:

  "If you need knowledge, use RAG. If you need behavior, try
   prompting first. If prompting fails, fine-tune."
""")

    # ── Save results ──────────────────────────────────────────────

    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "decision_matrix.json", "w") as f:
        json.dump(all_results, f, indent=2)

    print(f"Results saved to {results_dir / 'decision_matrix.json'}")


if __name__ == "__main__":
    demonstrate_decision_matrix()
