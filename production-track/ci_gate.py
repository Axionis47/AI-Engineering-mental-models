"""
CI gate: fail the build if eval summary violates thresholds.
"""

from __future__ import annotations

import argparse
import json
import sys


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True, help="Path to summary.json")
    p.add_argument("--min-success", type=float, default=0.8)
    p.add_argument("--max-cost", type=float, default=0.02)
    p.add_argument("--agent", default="tool")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.summary, "r", encoding="utf-8") as f:
        summary = json.load(f)

    agent = summary.get("by_agent", {}).get(args.agent)
    if not agent:
        print(f"Agent not found in summary: {args.agent}")
        sys.exit(2)

    success = agent.get("success_rate", 0)
    avg_cost = agent.get("avg_cost_usd", 0)

    if success < args.min_success:
        print(f"FAIL: success_rate {success} < {args.min_success}")
        sys.exit(1)

    if avg_cost > args.max_cost:
        print(f"FAIL: avg_cost_usd {avg_cost} > {args.max_cost}")
        sys.exit(1)

    print("PASS: CI gate satisfied")


if __name__ == "__main__":
    main()
