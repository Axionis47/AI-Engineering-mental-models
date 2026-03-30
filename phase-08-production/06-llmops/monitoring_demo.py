"""
LLMOps monitoring demo.

Reads sample request logs and computes SLOs, error rates, and cost metrics.
"""

import json
from pathlib import Path
from statistics import mean


def percentile(values, p):
    if not values:
        return 0
    values = sorted(values)
    k = int(round((p / 100.0) * (len(values) - 1)))
    return values[k]


def main() -> None:
    path = Path(__file__).parent / "sample_requests.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]

    success_rate = mean([r["success"] for r in rows])
    latencies = [r["latency_ms"] for r in rows]
    p95 = percentile(latencies, 95)

    total_cost = sum([r["cost_usd"] for r in rows])
    successes = sum([r["success"] for r in rows])
    cost_per_success = total_cost / max(1, successes)

    errors = {}
    for r in rows:
        if r["error"]:
            errors[r["error"]] = errors.get(r["error"], 0) + 1
    safety_violations = sum(
        count
        for err, count in errors.items()
        if any(marker in err for marker in ["prompt_injection", "secret", "policy", "unsafe"])
    )

    print("LLMOps Summary")
    print("success_rate:", round(success_rate, 3))
    print("p95_latency_ms:", p95)
    print("cost_per_success_usd:", round(cost_per_success, 4))
    print("top_errors:", errors)
    print("safety_violations:", safety_violations)

    summary = {
        "success_rate": round(success_rate, 4),
        "p95_latency_ms": p95,
        "cost_per_success_usd": round(cost_per_success, 6),
        "errors": errors,
        "safety_violations": int(safety_violations),
    }

    out = Path(__file__).parent / "sample_summary.json"
    out.write_text(json.dumps(summary, indent=2))
    print("wrote", out)


if __name__ == "__main__":
    main()
