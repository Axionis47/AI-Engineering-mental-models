"""
Capstone runner: compares naive vs tool agents and generates charts.
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "04-harness"))

from agents import get_agent  # type: ignore
from core import load_cases, run_suite, compute_summary, write_jsonl, write_json  # type: ignore


def main() -> None:
    cases = load_cases(str(Path(__file__).resolve().parent / "capstone_evals.json"))

    results = []
    for agent_name in ["naive", "tool"]:
        agent = get_agent(agent_name, seed=7)
        results.extend(run_suite(cases, agent))

    out_dir = ROOT / "results" / "sample_runs"
    out_dir.mkdir(parents=True, exist_ok=True)

    results_path = out_dir / "capstone_results.jsonl"
    summary_path = out_dir / "capstone_summary.json"

    write_jsonl(str(results_path), results)
    write_json(str(summary_path), compute_summary(results))

    print(f"Wrote {results_path}")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
