"""
Complexity Ladder: When to Upgrade Your Approach

WHY THIS EXISTS:
Engineers love building complex systems. The Complexity Ladder shows
when you've earned the right to add complexity — and when you haven't.

THE PATTERN:
Each rung of the ladder solves a specific failure mode.
Don't climb until the current rung fails.

    Rung 1: Direct prompt  (baseline — always start here)
    Rung 2: Few-shot examples  (when format/style matters)
    Rung 3: RAG  (when custom knowledge is needed)
    Rung 4: Agent with tools  (when real-time data is needed)
    Rung 5: Fine-tuning  (when behavior must fundamentally change)
    Rung 6: Multi-agent  (when tasks are parallelizable and specialized)

RUN THIS:
    python3 complexity_ladder.py

OBSERVE:
- How each rung fixes the previous rung's failure
- How quickly complexity (and cost) scales
- Why most problems are solved by Rung 1-3
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# THE LADDER
# ============================================================

LADDER = [
    {
        "rung": 1,
        "name": "Direct Prompt",
        "description": "Single prompt, no extras",
        "setup_time": "5 minutes",
        "cost_multiplier": 1.0,
        "latency_multiplier": 1.0,
        "failure_modes": ["Lacks specific knowledge", "Inconsistent format"],
        "upgrade_signal": "Model doesn't know your domain-specific facts",
        "example": "Summarize this text: {input}",
    },
    {
        "rung": 2,
        "name": "Few-Shot / Structured Prompt",
        "description": "Add examples and formatting rules",
        "setup_time": "1-2 hours",
        "cost_multiplier": 1.3,
        "latency_multiplier": 1.1,
        "failure_modes": ["Still lacks custom knowledge", "Examples use context window"],
        "upgrade_signal": "Model needs knowledge it wasn't trained on",
        "example": "Here are 3 examples of good summaries: ... Now summarize: {input}",
    },
    {
        "rung": 3,
        "name": "RAG (Retrieval-Augmented Generation)",
        "description": "Retrieve relevant documents before generating",
        "setup_time": "1-2 weeks",
        "cost_multiplier": 2.0,
        "latency_multiplier": 1.5,
        "failure_modes": ["Can't take actions", "Retrieval misses relevant docs"],
        "upgrade_signal": "Model needs to interact with external systems",
        "example": "Based on these retrieved docs: {docs} Answer: {question}",
    },
    {
        "rung": 4,
        "name": "Agent with Tools",
        "description": "LLM decides which tools to call and when",
        "setup_time": "2-4 weeks",
        "cost_multiplier": 4.0,
        "latency_multiplier": 3.0,
        "failure_modes": ["Wrong tool selection", "Loops", "Unpredictable behavior"],
        "upgrade_signal": "Model's behavior needs to be fundamentally different",
        "example": "You have tools: [search, calculator, api]. Answer: {question}",
    },
    {
        "rung": 5,
        "name": "Fine-Tuning",
        "description": "Train model weights on your data",
        "setup_time": "1-3 months",
        "cost_multiplier": 1.5,
        "latency_multiplier": 1.0,
        "failure_modes": ["Catastrophic forgetting", "Needs retraining", "Data quality issues"],
        "upgrade_signal": "Tasks are parallelizable and require deep specialization",
        "example": "Model trained on 10K examples of your specific task format",
    },
    {
        "rung": 6,
        "name": "Multi-Agent System",
        "description": "Multiple specialized agents coordinating",
        "setup_time": "2-6 months",
        "cost_multiplier": 10.0,
        "latency_multiplier": 5.0,
        "failure_modes": ["Coordination overhead", "Debugging nightmare", "Cost explosion"],
        "upgrade_signal": "(Rarely needed — most problems don't justify this)",
        "example": "Researcher agent → Analyst agent → Writer agent → Editor agent",
    },
]


def print_ladder():
    """Visualize the complexity ladder."""
    print("=" * 60)
    print("THE COMPLEXITY LADDER")
    print("=" * 60)
    print()
    print("Start at the bottom. Only climb when the current rung fails.")
    print()

    for rung in reversed(LADDER):
        bar = "█" * int(rung["cost_multiplier"] * 5)
        print(f"  Rung {rung['rung']}: {rung['name']}")
        print(f"  Cost: {bar} ({rung['cost_multiplier']}x)")
        print(f"  Setup: {rung['setup_time']}")
        print(f"  Upgrade when: {rung['upgrade_signal']}")
        if rung["rung"] < 6:
            print(f"  {'  │'}")
            print(f"  {'  │'} ↑ Only climb if Rung {rung['rung']} fails")
            print(f"  {'  │'}")
        print()


def analyze_scenario(problem: str):
    """Walk through the ladder for a specific problem."""
    print(f"\nSCENARIO: {problem}")
    print("-" * 50)

    for rung in LADDER:
        print(f"\n  Rung {rung['rung']}: {rung['name']}")
        print(f"    Try: {rung['example']}")
        print(f"    Known failure modes at this level:")
        for fm in rung["failure_modes"]:
            print(f"      • {fm}")

        if rung["rung"] < 6:
            print(f"    → Upgrade to Rung {rung['rung']+1} only if: {rung['upgrade_signal']}")


def demonstrate_complexity_ladder():
    """Show the ladder and walk through scenarios."""
    print_ladder()

    print("=" * 60)
    print("WALKING THE LADDER: Real Scenarios")
    print("=" * 60)

    scenarios = [
        {
            "problem": "Translate English emails to French",
            "correct_rung": 1,
            "reasoning": "Base models already know French. A direct prompt works.",
        },
        {
            "problem": "Answer questions about your company's 500-page employee handbook",
            "correct_rung": 3,
            "reasoning": "Too much knowledge for a prompt (Rung 1 fails). Knowledge is specific (Rung 2 fails). RAG retrieves relevant sections.",
        },
        {
            "problem": "Book flights and hotels based on user preferences",
            "correct_rung": 4,
            "reasoning": "Needs to call booking APIs (Rungs 1-3 can't act). Agent with tools can search, compare, and book.",
        },
        {
            "problem": "Generate medical reports in your hospital's exact template format",
            "correct_rung": 5,
            "reasoning": "Specific formatting + medical domain. Few-shot helps but isn't reliable enough. Fine-tuning on example reports ensures consistency.",
        },
    ]

    for s in scenarios:
        analyze_scenario(s["problem"])
        print(f"\n    ✅ RECOMMENDATION: Rung {s['correct_rung']} — {LADDER[s['correct_rung']-1]['name']}")
        print(f"    Reasoning: {s['reasoning']}")
        print()

    print("=" * 60)
    print("THE KEY INSIGHT")
    print("=" * 60)
    print("""
Most real-world problems are solved at Rung 1-3.

The distribution looks like this:
  Rung 1 (Direct Prompt):     ~40% of problems
  Rung 2 (Few-Shot):          ~25% of problems
  Rung 3 (RAG):               ~20% of problems
  Rung 4 (Agent):             ~10% of problems
  Rung 5 (Fine-Tuning):        ~4% of problems
  Rung 6 (Multi-Agent):        ~1% of problems

If you're reaching for Rung 5-6, ask yourself:
"Have I REALLY tried and failed at Rung 1-4?"
""")

    # Save results
    results = {
        "ladder": LADDER,
        "scenarios": scenarios,
    }
    Path("results").mkdir(exist_ok=True)
    with open("results/complexity_ladder_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to results/complexity_ladder_results.json")


if __name__ == "__main__":
    demonstrate_complexity_ladder()
