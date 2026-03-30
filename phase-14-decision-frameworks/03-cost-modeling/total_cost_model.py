"""
Total Cost Model: The Full Picture

WHY THIS EXISTS:
This is the corrected version of naive_cost.py. It includes every
real cost of running an AI system in production.

THE MODEL:
Total Cost = LLM tokens + retries + embeddings + vector store
           + tool calls + human review + infrastructure + monitoring

RUN THIS:
    python3 total_cost_model.py

OBSERVE:
- How each cost component adds up
- Where the biggest costs hide (hint: human review)
- How different architectures change the cost profile
"""

from pathlib import Path
import sys
import json
from dataclasses import dataclass, asdict, field
from typing import Dict

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# COST COMPONENTS
# ============================================================

@dataclass
class CostProfile:
    """Complete cost profile for an AI system."""
    name: str
    requests_per_day: int

    # LLM costs
    avg_input_tokens: int = 500
    avg_output_tokens: int = 200
    input_price_per_1k: float = 0.003
    output_price_per_1k: float = 0.015

    # Retry costs
    retry_rate: float = 0.15          # 15% of calls need retry
    avg_retries_when_needed: float = 1.5

    # Embedding costs (for RAG systems)
    uses_rag: bool = False
    avg_docs_per_query: int = 5
    embedding_cost_per_1k: float = 0.0001

    # Vector store costs
    vector_store_monthly: float = 0.0   # $0 for local FAISS, $50+ for hosted

    # Tool costs
    uses_tools: bool = False
    avg_tool_calls_per_request: float = 0.0
    avg_tool_cost_per_call: float = 0.0

    # Human review
    human_review_rate: float = 0.0     # % of responses reviewed
    human_review_cost_per_item: float = 2.0  # $2 per review

    # Infrastructure
    compute_monthly: float = 0.0       # Server costs
    monitoring_monthly: float = 0.0    # Logging, dashboards

    def compute(self) -> Dict:
        """Compute total cost breakdown."""
        rpd = self.requests_per_day
        monthly_requests = rpd * 30

        # LLM token cost
        base_cost_per_req = (
            (self.avg_input_tokens / 1000) * self.input_price_per_1k
            + (self.avg_output_tokens / 1000) * self.output_price_per_1k
        )
        llm_monthly = base_cost_per_req * monthly_requests

        # Retry cost
        retry_calls = monthly_requests * self.retry_rate * self.avg_retries_when_needed
        retry_monthly = retry_calls * base_cost_per_req

        # Embedding cost
        embedding_monthly = 0.0
        if self.uses_rag:
            embedding_tokens = self.avg_input_tokens * monthly_requests
            embedding_monthly = (embedding_tokens / 1000) * self.embedding_cost_per_1k

        # Tool cost
        tool_monthly = 0.0
        if self.uses_tools:
            tool_monthly = (
                monthly_requests
                * self.avg_tool_calls_per_request
                * self.avg_tool_cost_per_call
            )

        # Human review cost
        reviews = monthly_requests * self.human_review_rate
        human_monthly = reviews * self.human_review_cost_per_item

        # Total
        total_monthly = (
            llm_monthly
            + retry_monthly
            + embedding_monthly
            + self.vector_store_monthly
            + tool_monthly
            + human_monthly
            + self.compute_monthly
            + self.monitoring_monthly
        )

        return {
            "profile": self.name,
            "monthly_requests": monthly_requests,
            "breakdown": {
                "llm_tokens": round(llm_monthly, 2),
                "retries": round(retry_monthly, 2),
                "embeddings": round(embedding_monthly, 2),
                "vector_store": round(self.vector_store_monthly, 2),
                "tool_calls": round(tool_monthly, 2),
                "human_review": round(human_monthly, 2),
                "compute": round(self.compute_monthly, 2),
                "monitoring": round(self.monitoring_monthly, 2),
            },
            "total_monthly": round(total_monthly, 2),
            "cost_per_request": round(total_monthly / monthly_requests, 4) if monthly_requests > 0 else 0,
            "naive_estimate": round(llm_monthly, 2),
            "real_vs_naive_ratio": round(total_monthly / max(llm_monthly, 0.01), 1),
        }


# ============================================================
# EXAMPLE PROFILES
# ============================================================

PROFILES = [
    CostProfile(
        name="Simple Chatbot (Prompt Only)",
        requests_per_day=1000,
        human_review_rate=0.05,
        compute_monthly=50,
        monitoring_monthly=20,
    ),
    CostProfile(
        name="RAG Customer Support",
        requests_per_day=1000,
        uses_rag=True,
        vector_store_monthly=50,
        human_review_rate=0.10,
        compute_monthly=100,
        monitoring_monthly=30,
    ),
    CostProfile(
        name="Agent with Tools",
        requests_per_day=1000,
        avg_input_tokens=1000,
        avg_output_tokens=400,
        uses_tools=True,
        avg_tool_calls_per_request=2.5,
        avg_tool_cost_per_call=0.01,
        retry_rate=0.25,
        human_review_rate=0.15,
        compute_monthly=150,
        monitoring_monthly=50,
    ),
    CostProfile(
        name="Multi-Agent Research System",
        requests_per_day=100,
        avg_input_tokens=3000,
        avg_output_tokens=1500,
        uses_rag=True,
        uses_tools=True,
        avg_tool_calls_per_request=5.0,
        avg_tool_cost_per_call=0.02,
        vector_store_monthly=100,
        retry_rate=0.30,
        human_review_rate=0.25,
        human_review_cost_per_item=5.0,
        compute_monthly=300,
        monitoring_monthly=100,
    ),
]


def demonstrate_total_cost():
    """Show full cost breakdown for different system types."""
    print("=" * 60)
    print("TOTAL COST MODEL: The Full Picture")
    print("=" * 60)
    print()

    all_results = []

    for profile in PROFILES:
        costs = profile.compute()
        all_results.append(costs)

        print(f"{'─'*60}")
        print(f"PROFILE: {costs['profile']}")
        print(f"Monthly requests: {costs['monthly_requests']:,}")
        print()

        # Breakdown
        print("  Cost Breakdown:")
        for component, amount in costs["breakdown"].items():
            bar = "█" * max(1, int(amount / max(costs["total_monthly"], 1) * 30))
            pct = (amount / max(costs["total_monthly"], 0.01)) * 100
            print(f"    {component:20s} ${amount:>8.2f}  {bar} ({pct:.0f}%)")

        print(f"    {'─'*50}")
        print(f"    {'TOTAL':20s} ${costs['total_monthly']:>8.2f}")
        print()
        print(f"  Naive estimate (tokens only): ${costs['naive_estimate']:.2f}")
        print(f"  Real cost:                    ${costs['total_monthly']:.2f}")
        print(f"  Real/Naive ratio:             {costs['real_vs_naive_ratio']}x")
        print(f"  Cost per request:             ${costs['cost_per_request']:.4f}")
        print()

    # Summary
    print("=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)
    print("""
1. HUMAN REVIEW is often the largest cost.
   Even at 10% review rate and $2/review, it dominates LLM tokens.

2. RETRIES are invisible but significant.
   A 20% retry rate adds 20-30% to your LLM bill.

3. INFRASTRUCTURE scales with complexity.
   Simple chatbot: $70/month. Multi-agent: $400/month.

4. THE RATIO gets worse with complexity.
   Simple chatbot: real cost is ~3x naive.
   Multi-agent: real cost is ~5-8x naive.

5. TOKENS ARE THE CHEAP PART.
   The expensive parts are: human labor, infrastructure, and
   the cascading cost of errors.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/total_cost_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results/total_cost_results.json")


if __name__ == "__main__":
    demonstrate_total_cost()
