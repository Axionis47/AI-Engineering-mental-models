"""
Decision Tree: Interactive System Design Advisor

WHY THIS EXISTS:
This is the capstone of the Decision Frameworks phase. It walks you
through a structured decision process and outputs a system design
recommendation with justification.

THE PROCESS:
1. Define the problem
2. Assess constraints
3. Select approach (prompting vs RAG vs fine-tuning)
4. Select architecture (direct call vs chain vs agent)
5. Identify risks
6. Generate implementation checklist

RUN THIS:
    python3 decision_tree.py

OBSERVE:
- How structured questions eliminate bad options
- How constraints drive architecture more than requirements do
- How the output is a complete, actionable design brief
"""

from pathlib import Path
import sys
import json
from dataclasses import dataclass, asdict
from typing import List, Optional

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# DECISION TREE
# ============================================================

@dataclass
class DesignBrief:
    problem: str
    constraints: dict
    recommended_approach: str
    recommended_architecture: str
    approach_reasoning: List[str]
    architecture_reasoning: List[str]
    risks: List[dict]
    implementation_checklist: List[str]
    estimated_complexity: str
    estimated_setup_time: str


def select_approach(
    needs_custom_knowledge: bool,
    knowledge_changes: bool,
    needs_custom_behavior: bool,
    has_training_data: bool,
) -> tuple:
    """Select between prompting, RAG, and fine-tuning."""
    reasoning = []

    if not needs_custom_knowledge and not needs_custom_behavior:
        reasoning.append("No custom knowledge or behavior needed → prompt engineering")
        return "prompt_engineering", reasoning

    if needs_custom_knowledge:
        if knowledge_changes:
            reasoning.append("Custom knowledge that changes → RAG (stays current without retraining)")
            return "rag", reasoning
        else:
            reasoning.append("Static custom knowledge → RAG (safer and simpler than fine-tuning)")
            if needs_custom_behavior and has_training_data:
                reasoning.append("Also needs custom behavior with data → consider RAG + fine-tuning")
                return "rag_plus_finetune", reasoning
            return "rag", reasoning

    if needs_custom_behavior:
        if has_training_data:
            reasoning.append("Custom behavior + training data → fine-tuning")
            return "fine_tuning", reasoning
        else:
            reasoning.append("Custom behavior but no training data → try few-shot prompting first")
            return "prompt_engineering", reasoning

    reasoning.append("Default: prompt engineering (simplest)")
    return "prompt_engineering", reasoning


def select_architecture(
    is_multi_step: bool,
    needs_tools: bool,
    needs_loop: bool,
    max_latency_ms: int,
    max_cost_per_call: float,
) -> tuple:
    """Select the right architecture."""
    reasoning = []

    if not is_multi_step:
        reasoning.append("Single-step task → direct LLM call")
        return "direct_call", reasoning

    if is_multi_step and not needs_tools and not needs_loop:
        reasoning.append("Multi-step but no tools or loops → LLM chain/pipeline")
        return "chain", reasoning

    if needs_tools and not needs_loop:
        reasoning.append("Needs tools but fixed flow → tool-augmented chain")
        return "tool_chain", reasoning

    if needs_loop:
        if max_latency_ms < 5000:
            reasoning.append("Needs loop but latency-constrained → single agent with strict limits")
            return "single_agent_limited", reasoning
        if max_cost_per_call > 0.50:
            reasoning.append("Needs loop, high cost tolerance → single agent")
            return "single_agent", reasoning
        reasoning.append("Needs loop → single agent (with cost cap)")
        return "single_agent", reasoning

    reasoning.append("Default: LLM chain")
    return "chain", reasoning


def identify_risks(approach: str, architecture: str) -> List[dict]:
    """Identify risks for the chosen design."""
    risks = []

    if "agent" in architecture:
        risks.append({
            "risk": "Agent loop without limit",
            "severity": "High",
            "mitigation": "Set max_iterations=10 and per-request cost cap",
        })
        risks.append({
            "risk": "Unpredictable tool selection",
            "severity": "Medium",
            "mitigation": "Add tool selection evals and logging",
        })

    if approach == "rag":
        risks.append({
            "risk": "Retrieval returns irrelevant documents",
            "severity": "High",
            "mitigation": "Add retrieval quality evals, re-ranking, query rewriting",
        })
        risks.append({
            "risk": "Stale data in vector store",
            "severity": "Medium",
            "mitigation": "Automated re-indexing pipeline with freshness checks",
        })

    if approach == "fine_tuning":
        risks.append({
            "risk": "Catastrophic forgetting",
            "severity": "High",
            "mitigation": "Use LoRA (not full fine-tune), eval general capabilities",
        })
        risks.append({
            "risk": "Training data quality issues",
            "severity": "High",
            "mitigation": "Data validation pipeline, deduplication, human review of samples",
        })

    # Universal risks
    risks.append({
        "risk": "Prompt injection / safety violation",
        "severity": "Medium",
        "mitigation": "Input/output guardrails, content policy, safety evals",
    })
    risks.append({
        "risk": "Cost exceeds budget at scale",
        "severity": "Medium",
        "mitigation": "Cost modeling (see Module 3), monitoring, alerts",
    })

    return risks


def generate_checklist(approach: str, architecture: str) -> List[str]:
    """Generate implementation checklist."""
    checklist = [
        "[ ] Define success metrics and eval criteria",
        "[ ] Set up local development environment (Ollama)",
    ]

    if approach == "prompt_engineering":
        checklist.extend([
            "[ ] Write initial system prompt",
            "[ ] Add few-shot examples if needed",
            "[ ] Test on 10+ diverse inputs",
            "[ ] Run eval suite (Phase 7 harness)",
        ])
    elif approach in ("rag", "rag_plus_finetune"):
        checklist.extend([
            "[ ] Prepare document corpus",
            "[ ] Implement chunking strategy",
            "[ ] Set up embedding pipeline",
            "[ ] Set up vector store (FAISS or Chroma)",
            "[ ] Implement retrieval + generation pipeline",
            "[ ] Add retrieval quality evals",
            "[ ] Test with production-scale documents",
        ])
    elif approach == "fine_tuning":
        checklist.extend([
            "[ ] Prepare training dataset (min 500 examples)",
            "[ ] Validate data quality (dedup, format check)",
            "[ ] Set up LoRA fine-tuning pipeline",
            "[ ] Train on small subset first (sanity check)",
            "[ ] Full training run",
            "[ ] Eval: task performance AND general capabilities",
            "[ ] Check for catastrophic forgetting",
        ])

    if "agent" in architecture:
        checklist.extend([
            "[ ] Define tool schemas with clear descriptions",
            "[ ] Set max_iterations limit",
            "[ ] Set per-request cost cap",
            "[ ] Add timeout",
            "[ ] Implement error handling and fallbacks",
            "[ ] Add structured logging (Phase 8)",
        ])

    checklist.extend([
        "[ ] Add input/output safety guardrails",
        "[ ] Set up monitoring and alerting",
        "[ ] Run full eval suite before deployment",
        "[ ] Document architecture decisions",
        "[ ] Create incident playbook",
    ])

    return checklist


# ============================================================
# SCENARIOS
# ============================================================

SCENARIOS = [
    {
        "name": "Internal Knowledge Base Q&A",
        "description": "Employees ask questions about company policies and procedures",
        "needs_custom_knowledge": True,
        "knowledge_changes": True,
        "needs_custom_behavior": False,
        "has_training_data": False,
        "is_multi_step": False,
        "needs_tools": False,
        "needs_loop": False,
        "max_latency_ms": 3000,
        "max_cost_per_call": 0.05,
    },
    {
        "name": "Automated Bug Triage",
        "description": "Classify incoming bug reports, assign severity, route to correct team",
        "needs_custom_knowledge": True,
        "knowledge_changes": False,
        "needs_custom_behavior": True,
        "has_training_data": True,
        "is_multi_step": True,
        "needs_tools": True,
        "needs_loop": False,
        "max_latency_ms": 10000,
        "max_cost_per_call": 0.10,
    },
    {
        "name": "Research Assistant",
        "description": "Search the web, read articles, synthesize findings into a report",
        "needs_custom_knowledge": False,
        "knowledge_changes": False,
        "needs_custom_behavior": False,
        "has_training_data": False,
        "is_multi_step": True,
        "needs_tools": True,
        "needs_loop": True,
        "max_latency_ms": 60000,
        "max_cost_per_call": 0.50,
    },
]


def demonstrate_decision_tree():
    """Walk through the decision tree for each scenario."""
    print("=" * 60)
    print("DECISION TREE: System Design Advisor")
    print("=" * 60)
    print()

    all_briefs = []

    for scenario in SCENARIOS:
        print(f"{'━'*60}")
        print(f"PROBLEM: {scenario['name']}")
        print(f"  {scenario['description']}")
        print(f"{'━'*60}")
        print()

        # Step 1: Select approach
        approach, approach_reasoning = select_approach(
            scenario["needs_custom_knowledge"],
            scenario["knowledge_changes"],
            scenario["needs_custom_behavior"],
            scenario["has_training_data"],
        )

        # Step 2: Select architecture
        architecture, arch_reasoning = select_architecture(
            scenario["is_multi_step"],
            scenario["needs_tools"],
            scenario["needs_loop"],
            scenario["max_latency_ms"],
            scenario["max_cost_per_call"],
        )

        # Step 3: Identify risks
        risks = identify_risks(approach, architecture)

        # Step 4: Generate checklist
        checklist = generate_checklist(approach, architecture)

        # Estimate complexity
        complexity_map = {
            "direct_call": "Low",
            "chain": "Low-Medium",
            "tool_chain": "Medium",
            "single_agent_limited": "Medium-High",
            "single_agent": "High",
        }
        time_map = {
            "direct_call": "1-2 days",
            "chain": "3-5 days",
            "tool_chain": "1-2 weeks",
            "single_agent_limited": "2-3 weeks",
            "single_agent": "3-4 weeks",
        }

        brief = DesignBrief(
            problem=scenario["name"],
            constraints={
                "max_latency_ms": scenario["max_latency_ms"],
                "max_cost_per_call": scenario["max_cost_per_call"],
            },
            recommended_approach=approach,
            recommended_architecture=architecture,
            approach_reasoning=approach_reasoning,
            architecture_reasoning=arch_reasoning,
            risks=[r for r in risks],
            implementation_checklist=checklist,
            estimated_complexity=complexity_map.get(architecture, "Medium"),
            estimated_setup_time=time_map.get(architecture, "2-3 weeks"),
        )

        # Display
        print(f"  RECOMMENDED APPROACH: {approach.replace('_', ' ').title()}")
        for r in approach_reasoning:
            print(f"    → {r}")
        print()

        print(f"  RECOMMENDED ARCHITECTURE: {architecture.replace('_', ' ').title()}")
        for r in arch_reasoning:
            print(f"    → {r}")
        print()

        print(f"  COMPLEXITY: {brief.estimated_complexity}")
        print(f"  ESTIMATED SETUP: {brief.estimated_setup_time}")
        print()

        print(f"  TOP RISKS:")
        for risk in risks[:3]:
            print(f"    ⚠️  {risk['risk']} [{risk['severity']}]")
            print(f"       Mitigation: {risk['mitigation']}")
        print()

        print(f"  IMPLEMENTATION CHECKLIST ({len(checklist)} items):")
        for item in checklist[:5]:
            print(f"    {item}")
        if len(checklist) > 5:
            print(f"    ... and {len(checklist) - 5} more items")
        print()

        all_briefs.append(asdict(brief))

    print("=" * 60)
    print("THE DECISION PROCESS")
    print("=" * 60)
    print("""
For any new AI system:

1. DEFINE the problem clearly (1 sentence)
2. LIST your constraints (latency, cost, reliability)
3. SELECT approach: prompting → RAG → fine-tuning
4. SELECT architecture: direct → chain → agent
5. IDENTIFY risks specific to your choices
6. GENERATE checklist and estimate scope
7. BUILD the simplest version first
8. EVAL before adding complexity

This process takes 30 minutes and saves 3 months.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/decision_tree_results.json", "w") as f:
        json.dump(all_briefs, f, indent=2)
    print("Results saved to results/decision_tree_results.json")


if __name__ == "__main__":
    demonstrate_decision_tree()
