"""
Architecture Advisor: Input Constraints, Get Recommendations

WHY THIS EXISTS:
Choosing between a direct LLM call, a chain, a single agent, and a
multi-agent system is the most consequential architecture decision in
AI engineering. This tool helps you make it systematically.

THE FRAMEWORK:
- Define your constraints (latency, cost, reliability, complexity)
- Score each architecture against those constraints
- Get a recommendation with reasoning

RUN THIS:
    python3 architecture_advisor.py

OBSERVE:
- How constraints eliminate architectures
- Why "agent" is rarely the right first choice
- How latency and cost scale with complexity
"""

from pathlib import Path
import sys
import json
from dataclasses import dataclass, asdict
from typing import List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# ARCHITECTURE DEFINITIONS
# ============================================================

@dataclass
class Architecture:
    name: str
    description: str
    latency_range: str
    cost_range: str
    reliability: str
    debug_difficulty: str
    best_for: str
    # Scoring weights (higher = better fit for that constraint)
    latency_score: int      # 1-5 (5 = fastest)
    cost_score: int         # 1-5 (5 = cheapest)
    reliability_score: int  # 1-5 (5 = most reliable)
    flexibility_score: int  # 1-5 (5 = most flexible)
    simplicity_score: int   # 1-5 (5 = simplest)


ARCHITECTURES = [
    Architecture(
        name="Direct LLM Call",
        description="Single prompt → single response. No loops, no tools.",
        latency_range="100-500ms",
        cost_range="$0.001-0.01",
        reliability="Very High",
        debug_difficulty="Trivial",
        best_for="Classification, summarization, translation, simple Q&A",
        latency_score=5, cost_score=5, reliability_score=5, flexibility_score=1, simplicity_score=5,
    ),
    Architecture(
        name="LLM Chain / Pipeline",
        description="Fixed sequence of LLM calls. Step 1 → Step 2 → Step 3.",
        latency_range="300-2000ms",
        cost_range="$0.003-0.05",
        reliability="High",
        debug_difficulty="Easy",
        best_for="Multi-step processing, extract-then-analyze, summarize-then-format",
        latency_score=4, cost_score=4, reliability_score=4, flexibility_score=2, simplicity_score=4,
    ),
    Architecture(
        name="RAG Pipeline",
        description="Retrieve documents → feed to LLM → generate answer.",
        latency_range="500-3000ms",
        cost_range="$0.005-0.05",
        reliability="High",
        debug_difficulty="Moderate",
        best_for="Knowledge-grounded Q&A, document search, custom knowledge bases",
        latency_score=3, cost_score=3, reliability_score=4, flexibility_score=3, simplicity_score=3,
    ),
    Architecture(
        name="Single Agent (with tools)",
        description="LLM in a loop. Decides which tools to call, when to stop.",
        latency_range="1-30s",
        cost_range="$0.01-0.50",
        reliability="Medium",
        debug_difficulty="Hard",
        best_for="Open-ended tasks, tool selection, multi-step reasoning with actions",
        latency_score=2, cost_score=2, reliability_score=3, flexibility_score=4, simplicity_score=2,
    ),
    Architecture(
        name="Multi-Agent System",
        description="Multiple specialized agents coordinating on subtasks.",
        latency_range="5-120s",
        cost_range="$0.10-5.00",
        reliability="Low",
        debug_difficulty="Very Hard",
        best_for="Large-scale research, complex workflows with independent subtasks",
        latency_score=1, cost_score=1, reliability_score=1, flexibility_score=5, simplicity_score=1,
    ),
]


@dataclass
class Constraints:
    """User-defined constraints for their system."""
    name: str
    max_latency_ms: int         # Maximum acceptable latency
    max_cost_per_call: float    # Maximum cost per request
    reliability_priority: int   # 1-5 (5 = must be very reliable)
    flexibility_priority: int   # 1-5 (5 = must handle diverse tasks)
    simplicity_priority: int    # 1-5 (5 = must be easy to maintain)


EXAMPLE_CONSTRAINTS = [
    Constraints("Customer-facing chatbot", 2000, 0.05, 5, 2, 4),
    Constraints("Internal research tool", 30000, 0.50, 3, 5, 2),
    Constraints("Real-time content moderation", 500, 0.01, 5, 1, 5),
    Constraints("Automated code review", 60000, 1.00, 3, 4, 2),
    Constraints("Email triage and routing", 5000, 0.02, 4, 2, 4),
]


def score_architecture(arch: Architecture, constraints: Constraints) -> dict:
    """Score an architecture against user constraints."""
    # Weighted score based on priorities
    score = (
        arch.latency_score * 3  # Latency always matters
        + arch.cost_score * 2  # Cost always matters
        + arch.reliability_score * constraints.reliability_priority
        + arch.flexibility_score * constraints.flexibility_priority
        + arch.simplicity_score * constraints.simplicity_priority
    )

    # Hard disqualifications
    disqualified = False
    disqualify_reason = None

    # Parse latency range and check against constraint
    max_arch_latency = int(arch.latency_range.split("-")[1].replace("ms", "").replace("s", "000"))
    if max_arch_latency > constraints.max_latency_ms * 1.5:
        disqualified = True
        disqualify_reason = f"Latency {arch.latency_range} exceeds {constraints.max_latency_ms}ms limit"

    # Parse cost range
    max_arch_cost = float(arch.cost_range.split("-")[1].replace("$", ""))
    if max_arch_cost > constraints.max_cost_per_call * 2:
        disqualified = True
        disqualify_reason = f"Cost {arch.cost_range} exceeds ${constraints.max_cost_per_call} limit"

    return {
        "architecture": arch.name,
        "score": score,
        "disqualified": disqualified,
        "disqualify_reason": disqualify_reason,
    }


def recommend(constraints: Constraints) -> list:
    """Rank architectures for given constraints."""
    scored = []
    for arch in ARCHITECTURES:
        result = score_architecture(arch, constraints)
        scored.append(result)
    # Sort: non-disqualified first, then by score descending
    scored.sort(key=lambda x: (-int(not x["disqualified"]), -x["score"]))
    return scored


def demonstrate_architecture_advisor():
    """Run the advisor on example scenarios."""
    print("=" * 60)
    print("ARCHITECTURE ADVISOR")
    print("=" * 60)
    print()
    print("For each scenario, we score 5 architectures against the")
    print("constraints and recommend the best fit.")
    print()

    all_results = []

    for constraints in EXAMPLE_CONSTRAINTS:
        print("-" * 60)
        print(f"SCENARIO: {constraints.name}")
        print(f"  Max latency: {constraints.max_latency_ms}ms")
        print(f"  Max cost: ${constraints.max_cost_per_call}")
        print(f"  Reliability priority: {constraints.reliability_priority}/5")
        print(f"  Flexibility priority: {constraints.flexibility_priority}/5")
        print(f"  Simplicity priority: {constraints.simplicity_priority}/5")
        print()

        rankings = recommend(constraints)

        for i, r in enumerate(rankings):
            marker = " ← RECOMMENDED" if i == 0 else ""
            status = "❌ DISQUALIFIED" if r["disqualified"] else f"Score: {r['score']}"
            print(f"  {i+1}. {r['architecture']:30s} {status}{marker}")
            if r["disqualified"]:
                print(f"     Reason: {r['disqualify_reason']}")

        print()
        all_results.append({
            "scenario": constraints.name,
            "constraints": asdict(constraints),
            "rankings": rankings,
        })

    print("=" * 60)
    print("PATTERNS OBSERVED")
    print("=" * 60)
    print("""
1. Customer-facing systems almost always need Direct Call or Chain.
   Agents are too slow and unpredictable for real-time users.

2. Internal tools can afford agents because latency tolerance is higher.

3. Multi-Agent is disqualified in MOST scenarios by cost and latency.
   It's justified only for large, parallelizable research tasks.

4. RAG Pipeline is the sweet spot for most knowledge-intensive tasks.

5. The simplest architecture that meets constraints is always right.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/architecture_advisor_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results/architecture_advisor_results.json")


if __name__ == "__main__":
    demonstrate_architecture_advisor()
