"""
Run capstone evals using the Phase 7 harness.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

# Import harness
sys.path.append(str(ROOT / "phase-07-agentic-evals" / "04-harness"))
from core import run_suite, compute_summary, write_jsonl, write_json  # type: ignore

from capstone.app.agent import CapstoneAgent


def load_cases(path: Path):
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        return []
    if path.suffix == ".jsonl":
        return [json.loads(line) for line in text.splitlines() if line.strip()]
    return json.loads(text)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--cases", default=str(Path(__file__).parent / "cases.jsonl"))
    p.add_argument("--out-dir", default=str(Path(__file__).parent / "results"))
    p.add_argument("--run-id", default=None)
    p.add_argument("--model", default=None)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()

    cases_path = Path(args.cases)
    cases = load_cases(cases_path)

    agent = CapstoneAgent(model=args.model, seed=args.seed)
    results = run_suite(
        cases,
        agent,
        run_id=args.run_id,
        model_name=args.model,
        seed=args.seed,
    )
    summary = compute_summary(results)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    write_jsonl(str(out_dir / "results.jsonl"), results)
    write_json(str(out_dir / "summary.json"), summary)

    print("wrote", out_dir / "results.jsonl")
    print("wrote", out_dir / "summary.json")


if __name__ == "__main__":
    main()
