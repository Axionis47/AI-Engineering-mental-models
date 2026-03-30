"""
Cost Simulator: Project Costs at Scale

WHY THIS EXISTS:
What costs $100/month at 1K requests can cost $50,000/month at 100K.
But costs don't always scale linearly — some get cheaper (bulk pricing),
some get more expensive (human review bottleneck).

THE SIMULATION:
Model total cost at multiple scales for different architectures.

RUN THIS:
    python3 cost_simulator.py

OBSERVE:
- How costs scale non-linearly
- Where economies of scale kick in
- Where costs explode (human review at high volume)
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# COST SIMULATOR
# ============================================================

SCALES = [100, 500, 1000, 5000, 10000, 50000, 100000]  # requests per day


def simulate_architecture(name: str, base_costs: dict, scaling_rules: dict) -> list:
    """
    Simulate costs at different scales.

    base_costs: costs at 1000 req/day baseline
    scaling_rules: how each cost component scales
    """
    results = []
    for rpd in SCALES:
        scale_factor = rpd / 1000  # relative to 1K baseline
        monthly_requests = rpd * 30

        costs = {}
        for component, base in base_costs.items():
            rule = scaling_rules.get(component, "linear")
            if rule == "linear":
                costs[component] = base * scale_factor
            elif rule == "sublinear":
                # Economies of scale (bulk pricing)
                costs[component] = base * (scale_factor ** 0.8)
            elif rule == "superlinear":
                # Gets more expensive per unit at scale (human review bottleneck)
                costs[component] = base * (scale_factor ** 1.3)
            elif rule == "fixed":
                costs[component] = base
            elif rule == "stepped":
                # Jumps at certain thresholds (e.g., need bigger server)
                if rpd <= 1000:
                    costs[component] = base
                elif rpd <= 10000:
                    costs[component] = base * 3
                else:
                    costs[component] = base * 8

        total = sum(costs.values())
        cost_per_request = total / monthly_requests if monthly_requests > 0 else 0

        results.append({
            "requests_per_day": rpd,
            "monthly_requests": monthly_requests,
            "costs": {k: round(v, 2) for k, v in costs.items()},
            "total_monthly": round(total, 2),
            "cost_per_request": round(cost_per_request, 4),
        })

    return results


# Architecture definitions at 1K req/day baseline
ARCHITECTURES = {
    "Simple Chatbot": {
        "base_costs": {
            "llm_tokens": 150,
            "retries": 25,
            "human_review": 300,
            "compute": 50,
            "monitoring": 20,
        },
        "scaling_rules": {
            "llm_tokens": "sublinear",     # Bulk pricing
            "retries": "linear",
            "human_review": "superlinear",  # Hiring more reviewers costs more per head
            "compute": "stepped",           # Need bigger server at thresholds
            "monitoring": "fixed",          # Same dashboards regardless of scale
        },
    },
    "RAG System": {
        "base_costs": {
            "llm_tokens": 150,
            "retries": 30,
            "embeddings": 15,
            "vector_store": 50,
            "human_review": 600,
            "compute": 100,
            "monitoring": 30,
        },
        "scaling_rules": {
            "llm_tokens": "sublinear",
            "retries": "linear",
            "embeddings": "sublinear",
            "vector_store": "stepped",
            "human_review": "superlinear",
            "compute": "stepped",
            "monitoring": "fixed",
        },
    },
    "Agent System": {
        "base_costs": {
            "llm_tokens": 450,
            "retries": 120,
            "tool_calls": 150,
            "human_review": 900,
            "compute": 150,
            "monitoring": 50,
        },
        "scaling_rules": {
            "llm_tokens": "sublinear",
            "retries": "linear",
            "tool_calls": "linear",
            "human_review": "superlinear",
            "compute": "stepped",
            "monitoring": "fixed",
        },
    },
}


def demonstrate_cost_simulation():
    """Run cost simulations and display results."""
    print("=" * 60)
    print("COST SIMULATOR: Projections at Scale")
    print("=" * 60)
    print()

    all_results = {}

    for arch_name, config in ARCHITECTURES.items():
        results = simulate_architecture(arch_name, config["base_costs"], config["scaling_rules"])
        all_results[arch_name] = results

        print(f"\n{'─'*60}")
        print(f"ARCHITECTURE: {arch_name}")
        print(f"{'─'*60}")
        print()
        print(f"  {'Req/Day':>10s}  {'Monthly Cost':>14s}  {'Per Request':>12s}  {'Bar'}")
        print(f"  {'─'*55}")

        for r in results:
            bar_len = min(40, max(1, int(r["total_monthly"] / 1000)))
            bar = "█" * bar_len
            print(f"  {r['requests_per_day']:>10,}  ${r['total_monthly']:>12,.2f}  ${r['cost_per_request']:>10.4f}  {bar}")

        # Cost per request trend
        min_cpr = results[0]["cost_per_request"]
        max_cpr = results[-1]["cost_per_request"]
        if max_cpr > min_cpr:
            print(f"\n  ⚠️  Cost per request INCREASES at scale ({min_cpr:.4f} → {max_cpr:.4f})")
            print(f"     This is driven by human review costs scaling superlinearly.")
        else:
            print(f"\n  ✅ Cost per request DECREASES at scale ({min_cpr:.4f} → {max_cpr:.4f})")

    # Comparison at 10K/day
    print(f"\n{'='*60}")
    print("COMPARISON AT 10,000 REQUESTS/DAY")
    print("=" * 60)
    print()
    for arch_name, results in all_results.items():
        r10k = next(r for r in results if r["requests_per_day"] == 10000)
        print(f"  {arch_name:20s}: ${r10k['total_monthly']:>10,.2f}/month  (${r10k['cost_per_request']:.4f}/req)")

    print(f"\n{'='*60}")
    print("KEY TAKEAWAYS")
    print("=" * 60)
    print("""
1. HUMAN REVIEW dominates at scale.
   At 100K req/day, reviewers cost more than everything else combined.

2. COST PER REQUEST often INCREASES with scale.
   This is counter-intuitive but real: superlinear costs (hiring,
   quality control) outweigh sublinear savings (bulk token pricing).

3. ARCHITECTURE CHOICE MATTERS MORE AT SCALE.
   At 100 req/day, all architectures cost roughly the same.
   At 100K req/day, agents cost 3-5x more than simple chatbots.

4. AUTOMATE REVIEW TO SURVIVE.
   The #1 way to reduce cost at scale: replace human review with
   automated evals (Phase 7). This is where evals pay for themselves.

5. MODEL YOUR COSTS BEFORE YOU BUILD.
   Run this simulation with YOUR numbers before committing to an
   architecture. The difference between "cheap" and "expensive"
   is often just the scaling rule of one component.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/cost_simulation_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results/cost_simulation_results.json")


if __name__ == "__main__":
    demonstrate_cost_simulation()
