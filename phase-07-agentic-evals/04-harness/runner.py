"""
Eval runner CLI.

Example:
    python 04-harness/runner.py --agent tool --evals 04-harness/evals.json --out results.jsonl --summary summary.json
"""

from __future__ import annotations

import argparse
import os

from agents import get_agent
from core import load_cases, run_suite, compute_summary, write_jsonl, write_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run evals for an agent")
    parser.add_argument("--evals", default="04-harness/evals.json", help="Path to eval cases JSON")
    parser.add_argument("--agent", default="tool", help="Agent type: naive | tool | mock | ollama")
    parser.add_argument("--out", default="results.jsonl", help="Output JSONL path")
    parser.add_argument("--summary", default="summary.json", help="Output summary JSON path")
    parser.add_argument("--seed", type=int, default=0, help="Random seed")
    parser.add_argument("--run-id", default=None, help="Optional run identifier")
    parser.add_argument("--model-name", default=None, help="Model name metadata")
    parser.add_argument("--dataset-version", default=None, help="Dataset version metadata")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not os.path.exists(args.evals):
        raise FileNotFoundError(f"Eval file not found: {args.evals}")

    cases = load_cases(args.evals)
    agent = get_agent(args.agent, seed=args.seed)

    model_name = args.model_name
    if model_name is None and args.agent == "ollama":
        model_name = os.getenv("OLLAMA_MODEL")
    results = run_suite(
        cases,
        agent,
        run_id=args.run_id,
        model_name=model_name,
        seed=args.seed,
        dataset_version=args.dataset_version,
    )
    summary = compute_summary(results)

    write_jsonl(args.out, results)
    write_json(args.summary, summary)

    print(f"Wrote {len(results)} results to {args.out}")
    print(f"Wrote summary to {args.summary}")


if __name__ == "__main__":
    main()
