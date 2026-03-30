"""
Naive Cost Estimation: The "$0.01 Per Call" Illusion

WHY THIS EXISTS:
When someone says "LLM calls are cheap," they're looking at one line
of the bill. This demo shows what they're missing.

THE PROBLEM:
The visible cost (API token charge) is typically 10-20% of the real
cost of running an AI system. The rest is hidden in:
- Retries and error handling
- Embedding computation
- Vector store operations
- Tool call execution
- Human review time
- Infrastructure overhead

RUN THIS:
    python3 naive_cost.py

OBSERVE:
- How a "$0.01 call" becomes a "$0.15 request" with retries
- How embedding + retrieval adds up at scale
- Why the real cost is 5-10x the visible cost
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# NAIVE COST MODEL (What most people calculate)
# ============================================================

def naive_cost_estimate(
    requests_per_day: int,
    avg_input_tokens: int = 500,
    avg_output_tokens: int = 200,
    input_price_per_1k: float = 0.003,
    output_price_per_1k: float = 0.015,
) -> dict:
    """The cost estimate that goes in the pitch deck."""
    cost_per_request = (
        (avg_input_tokens / 1000) * input_price_per_1k
        + (avg_output_tokens / 1000) * output_price_per_1k
    )
    daily_cost = cost_per_request * requests_per_day
    monthly_cost = daily_cost * 30

    return {
        "cost_per_request": cost_per_request,
        "daily_cost": daily_cost,
        "monthly_cost": monthly_cost,
        "items_included": ["LLM input tokens", "LLM output tokens"],
        "items_missing": [
            "Retries (avg 1.2x multiplier)",
            "Embedding computation",
            "Vector store queries",
            "Tool execution costs",
            "Human review labor",
            "Infrastructure (compute, storage, networking)",
            "Monitoring and logging",
            "Error recovery and fallback calls",
        ],
    }


# ============================================================
# DEMONSTRATION
# ============================================================

def demonstrate_naive_cost():
    """Show the gap between naive and real costs."""
    print("=" * 60)
    print("THE NAIVE COST ESTIMATE")
    print("=" * 60)
    print()
    print("Scenario: Customer support bot handling 1,000 requests/day")
    print()

    estimates = []
    for scale_name, rpd in [("Small (100/day)", 100), ("Medium (1K/day)", 1000), ("Large (10K/day)", 10000)]:
        naive = naive_cost_estimate(rpd)
        estimates.append({"scale": scale_name, **naive})

        print(f"  {scale_name}:")
        print(f"    Per request: ${naive['cost_per_request']:.4f}")
        print(f"    Monthly:     ${naive['monthly_cost']:.2f}")
        print()

    print("=" * 60)
    print("WHAT'S MISSING FROM THIS ESTIMATE")
    print("=" * 60)
    print()
    for item in estimates[0]["items_missing"]:
        print(f"  ❌ {item}")

    print()
    print("THE REAL COST is typically 5-10x the naive estimate.")
    print("See total_cost_model.py for the full picture.")
    print()

    print("=" * 60)
    print("WHY THIS MATTERS")
    print("=" * 60)
    print("""
A startup pitches: "Our AI costs $300/month to run."

Reality:
  LLM tokens:      $300/month  (what they quoted)
  + Retries:        $60/month   (20% of calls need retry)
  + Embeddings:     $45/month   (RAG embedding computation)
  + Vector store:   $50/month   (hosted Pinecone/Weaviate)
  + Tool APIs:      $100/month  (search, weather, etc.)
  + Human review:   $800/month  (10% of responses reviewed)
  + Infrastructure: $200/month  (servers, monitoring, logs)
  ────────────────────────────
  Actual cost:      $1,555/month

That's 5.2x the "pitch deck" estimate.

This is why cost modeling matters BEFORE you choose your architecture.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/naive_cost_results.json", "w") as f:
        json.dump(estimates, f, indent=2)
    print("Results saved to results/naive_cost_results.json")


if __name__ == "__main__":
    demonstrate_naive_cost()
