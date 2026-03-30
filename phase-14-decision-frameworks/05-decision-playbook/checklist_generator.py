"""
Checklist Generator: Project-Specific Implementation Checklists

WHY THIS EXISTS:
Generic checklists miss project-specific concerns. This tool generates
a tailored checklist based on your architecture choices, ensuring you
don't forget critical steps.

THE APPROACH:
- Input: architecture type, scale, domain, constraints
- Output: prioritized checklist with phases (setup → build → eval → deploy)

RUN THIS:
    python3 checklist_generator.py

OBSERVE:
- How checklists change based on architecture complexity
- How safety-critical domains add extra requirements
- How scale affects which items are mandatory vs optional
"""

from pathlib import Path
import sys
import json
from typing import List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# CHECKLIST COMPONENTS
# ============================================================

PHASE_SETUP = {
    "always": [
        "Define success criteria and key metrics",
        "Set up development environment",
        "Set up version control for prompts and configs",
    ],
    "rag": [
        "Prepare and clean document corpus",
        "Choose chunking strategy (see Phase 10)",
        "Set up vector store (FAISS for local, hosted for production)",
        "Set up embedding pipeline",
    ],
    "agent": [
        "Define tool catalog with clear schemas",
        "Implement each tool with error handling",
        "Set loop limits (max_iterations, timeout, cost_cap)",
    ],
    "fine_tuning": [
        "Prepare training dataset (min 500 examples)",
        "Validate data quality (dedup, format, balance)",
        "Set up training infrastructure (GPU or CPU with patience)",
    ],
}

PHASE_BUILD = {
    "always": [
        "Implement core logic (prompt / chain / agent)",
        "Add structured logging",
        "Add input validation",
        "Add output formatting",
    ],
    "rag": [
        "Implement retrieval pipeline",
        "Add query rewriting (see Phase 10)",
        "Add re-ranking if needed",
        "Test with production-scale documents",
    ],
    "agent": [
        "Implement agent loop with guardrails",
        "Add fallback for tool failures",
        "Add human escalation path",
        "Test edge cases (empty results, timeouts, loops)",
    ],
    "fine_tuning": [
        "Run training (start small, scale up)",
        "Validate: task performance improved",
        "Validate: general capabilities preserved",
        "Merge weights and export model",
    ],
}

PHASE_EVAL = {
    "always": [
        "Create golden test dataset (min 20 cases)",
        "Run eval suite (Phase 7 harness)",
        "Measure: accuracy, latency, cost per request",
        "Compare against baseline (simpler approach)",
    ],
    "rag": [
        "Eval retrieval quality (precision, recall)",
        "Eval answer faithfulness (grounded in sources?)",
        "Test with adversarial queries",
    ],
    "agent": [
        "Eval tool selection accuracy",
        "Eval loop termination (does it stop?)",
        "Stress test with edge cases",
        "Measure cost distribution (P50, P95, P99)",
    ],
    "safety_critical": [
        "Red-team testing (see Phase 13)",
        "Bias evaluation across demographic categories",
        "Prompt injection testing",
        "Human review sampling (10% of outputs)",
    ],
}

PHASE_DEPLOY = {
    "always": [
        "Set up monitoring dashboards",
        "Set up cost alerting",
        "Set up error rate alerting",
        "Write incident playbook",
        "Document architecture decisions",
    ],
    "high_scale": [
        "Load test at 2x expected traffic",
        "Set up auto-scaling",
        "Implement caching where possible",
        "Set up CI/CD pipeline with eval gates",
    ],
    "safety_critical": [
        "Enable content policy enforcement",
        "Set up human-in-the-loop review queue",
        "Configure audit logging",
        "Establish model update review process",
    ],
}


def generate_checklist(
    architecture: str,          # "direct", "rag", "agent", "fine_tuning"
    domain: str,                # "general", "medical", "financial", "legal"
    scale: str,                 # "small", "medium", "large"
    safety_critical: bool,
) -> dict:
    """Generate a tailored implementation checklist."""
    is_safety_critical = safety_critical or domain in ("medical", "financial", "legal")
    is_high_scale = scale in ("medium", "large")

    checklist = {"setup": [], "build": [], "eval": [], "deploy": []}

    # Setup
    checklist["setup"].extend(PHASE_SETUP["always"])
    if architecture in PHASE_SETUP:
        checklist["setup"].extend(PHASE_SETUP[architecture])

    # Build
    checklist["build"].extend(PHASE_BUILD["always"])
    if architecture in PHASE_BUILD:
        checklist["build"].extend(PHASE_BUILD[architecture])

    # Eval
    checklist["eval"].extend(PHASE_EVAL["always"])
    if architecture in PHASE_EVAL:
        checklist["eval"].extend(PHASE_EVAL[architecture])
    if is_safety_critical:
        checklist["eval"].extend(PHASE_EVAL["safety_critical"])

    # Deploy
    checklist["deploy"].extend(PHASE_DEPLOY["always"])
    if is_high_scale:
        checklist["deploy"].extend(PHASE_DEPLOY["high_scale"])
    if is_safety_critical:
        checklist["deploy"].extend(PHASE_DEPLOY["safety_critical"])

    total = sum(len(v) for v in checklist.values())
    return {
        "architecture": architecture,
        "domain": domain,
        "scale": scale,
        "safety_critical": is_safety_critical,
        "checklist": checklist,
        "total_items": total,
    }


def demonstrate_checklist_generator():
    """Generate checklists for different scenarios."""
    print("=" * 60)
    print("CHECKLIST GENERATOR")
    print("=" * 60)
    print()

    scenarios = [
        {"architecture": "direct", "domain": "general", "scale": "small", "safety_critical": False,
         "label": "Simple FAQ Chatbot"},
        {"architecture": "rag", "domain": "legal", "scale": "medium", "safety_critical": True,
         "label": "Legal Document Q&A"},
        {"architecture": "agent", "domain": "general", "scale": "large", "safety_critical": False,
         "label": "Customer Service Agent"},
        {"architecture": "fine_tuning", "domain": "medical", "scale": "medium", "safety_critical": True,
         "label": "Medical Report Generator"},
    ]

    all_results = []

    for s in scenarios:
        result = generate_checklist(s["architecture"], s["domain"], s["scale"], s["safety_critical"])
        all_results.append(result)

        print(f"{'─'*60}")
        print(f"SCENARIO: {s['label']}")
        print(f"  Architecture: {s['architecture']} | Domain: {s['domain']} | Scale: {s['scale']}")
        print(f"  Safety-critical: {'Yes' if result['safety_critical'] else 'No'}")
        print(f"  Total checklist items: {result['total_items']}")
        print()

        for phase_name, items in result["checklist"].items():
            print(f"  {phase_name.upper()} ({len(items)} items):")
            for item in items:
                print(f"    [ ] {item}")
            print()

    # Comparison
    print("=" * 60)
    print("CHECKLIST SIZE BY SCENARIO")
    print("=" * 60)
    print()
    for s, r in zip(scenarios, all_results):
        bar = "█" * (r["total_items"] // 2)
        print(f"  {s['label']:30s} {r['total_items']:3d} items  {bar}")

    print(f"""
KEY INSIGHT:
  A simple FAQ chatbot needs ~{all_results[0]['total_items']} checklist items.
  A medical agent needs ~{all_results[3]['total_items']} checklist items.

  Complexity isn't just about code — it's about everything
  you need to do RIGHT to ship safely.

  Before choosing a complex architecture, look at the checklist.
  Can your team complete all those items?
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/checklist_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results/checklist_results.json")


if __name__ == "__main__":
    demonstrate_checklist_generator()
