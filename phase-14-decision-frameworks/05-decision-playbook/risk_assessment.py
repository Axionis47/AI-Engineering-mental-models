"""
Risk Assessment: Identify What Can Go Wrong Before You Build

WHY THIS EXISTS:
Every architecture choice carries risks. A risk assessment before
building is cheaper than a post-mortem after failing.

THE FRAMEWORK:
For each risk:
- Probability (how likely?)
- Impact (how bad?)
- Risk score = Probability × Impact
- Mitigation (what reduces the risk?)

RUN THIS:
    python3 risk_assessment.py

OBSERVE:
- How different architectures have different risk profiles
- How "agent" architectures have the highest risk scores
- How mitigation changes the effective risk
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
# RISK CATALOG
# ============================================================

@dataclass
class Risk:
    name: str
    description: str
    probability: float          # 0.0 to 1.0
    impact: float              # 1 to 5 (5 = catastrophic)
    applies_to: List[str]     # ["all", "rag", "agent", "fine_tuning"]
    mitigation: str
    mitigation_effectiveness: float  # 0.0 to 1.0 (how much it reduces probability)

    @property
    def risk_score(self) -> float:
        return self.probability * self.impact

    @property
    def mitigated_score(self) -> float:
        reduced_prob = self.probability * (1 - self.mitigation_effectiveness)
        return reduced_prob * self.impact


RISK_CATALOG = [
    Risk("Hallucination", "Model generates plausible but false information",
         0.4, 4, ["all"], "RAG grounding + output verification", 0.6),
    Risk("Prompt Injection", "Malicious input manipulates model behavior",
         0.3, 4, ["all"], "Input sanitization + output filtering", 0.5),
    Risk("Cost Overrun", "Unexpected high costs from loops or retries",
         0.2, 3, ["agent"], "Cost caps + loop limits + alerting", 0.8),
    Risk("Agent Infinite Loop", "Agent never terminates on certain inputs",
         0.25, 4, ["agent"], "Max iterations + timeout + circuit breaker", 0.9),
    Risk("Retrieval Failure", "RAG returns irrelevant documents",
         0.35, 3, ["rag"], "Re-ranking + query rewriting + eval monitoring", 0.6),
    Risk("Stale Data", "Vector store contains outdated information",
         0.3, 3, ["rag"], "Automated re-indexing + freshness checks", 0.7),
    Risk("Catastrophic Forgetting", "Fine-tuned model loses general capabilities",
         0.4, 4, ["fine_tuning"], "LoRA (not full fine-tune) + capability eval", 0.7),
    Risk("Data Leakage", "Model memorizes and reproduces training data",
         0.2, 5, ["fine_tuning"], "Deduplication + privacy filtering + output checks", 0.5),
    Risk("Latency Spike", "Response time exceeds user tolerance",
         0.3, 2, ["agent"], "Timeout + caching + simpler fallback", 0.7),
    Risk("Silent Failure", "System gives wrong answer without any error",
         0.3, 5, ["all"], "Confidence scoring + monitoring + golden-set evals", 0.5),
    Risk("Tool Selection Error", "Agent picks wrong tool for the task",
         0.35, 3, ["agent"], "Clear tool descriptions + tool selection evals", 0.6),
    Risk("Context Overflow", "Important information dropped from context",
         0.25, 3, ["rag", "agent"], "Context budgeting + summarization (Phase 9)", 0.7),
]


def assess_risks(architecture: str) -> List[dict]:
    """Compute risk assessment for a given architecture."""
    applicable = []
    for risk in RISK_CATALOG:
        if "all" in risk.applies_to or architecture in risk.applies_to:
            applicable.append({
                "name": risk.name,
                "description": risk.description,
                "probability": risk.probability,
                "impact": risk.impact,
                "risk_score": round(risk.risk_score, 2),
                "mitigation": risk.mitigation,
                "mitigated_score": round(risk.mitigated_score, 2),
                "risk_reduction": f"{risk.mitigation_effectiveness*100:.0f}%",
            })
    applicable.sort(key=lambda x: x["risk_score"], reverse=True)
    return applicable


def demonstrate_risk_assessment():
    """Run risk assessment for different architectures."""
    print("=" * 60)
    print("RISK ASSESSMENT")
    print("=" * 60)
    print()

    architectures = ["direct", "rag", "agent", "fine_tuning"]
    all_results = {}

    for arch in architectures:
        risks = assess_risks(arch)
        all_results[arch] = risks
        total_risk = sum(r["risk_score"] for r in risks)
        total_mitigated = sum(r["mitigated_score"] for r in risks)

        print(f"{'─'*60}")
        print(f"ARCHITECTURE: {arch.replace('_', ' ').upper()}")
        print(f"Total risk score: {total_risk:.1f} → {total_mitigated:.1f} (with mitigations)")
        print(f"Risk reduction: {((total_risk - total_mitigated) / max(total_risk, 0.01) * 100):.0f}%")
        print()

        print(f"  {'Risk':<25s} {'Score':>6s} {'→ Mitigated':>12s} {'Reduction':>10s}")
        print(f"  {'─'*55}")
        for r in risks[:6]:
            bar_before = "█" * int(r["risk_score"] * 5)
            bar_after = "░" * int(r["mitigated_score"] * 5)
            print(f"  {r['name']:<25s} {r['risk_score']:>5.1f}  → {r['mitigated_score']:>5.1f}      {r['risk_reduction']:>6s}")

        print()

    # Cross-architecture comparison
    print("=" * 60)
    print("ARCHITECTURE RISK COMPARISON")
    print("=" * 60)
    print()
    print(f"  {'Architecture':<20s} {'Total Risk':>12s} {'After Mitigation':>18s}")
    print(f"  {'─'*52}")

    for arch in architectures:
        risks = all_results[arch]
        total = sum(r["risk_score"] for r in risks)
        mitigated = sum(r["mitigated_score"] for r in risks)
        bar = "█" * int(total * 2)
        bar_m = "░" * int(mitigated * 2)
        print(f"  {arch:<20s} {total:>10.1f}  {bar}  → {mitigated:>5.1f} {bar_m}")

    print(f"""

KEY INSIGHTS:
  1. AGENTS have the highest risk profile (loops, tools, cost, latency).
  2. MITIGATIONS reduce risk 50-90% — but you must IMPLEMENT them.
  3. SILENT FAILURE is the highest-impact risk across all architectures.
  4. A risk assessment takes 15 minutes. A production incident takes days.

THE RULE:
  For every risk with score > 1.5, you MUST have a mitigation
  in place before deploying. No exceptions.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/risk_assessment_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results/risk_assessment_results.json")


if __name__ == "__main__":
    demonstrate_risk_assessment()
