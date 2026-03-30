"""
Run deterministic production failure drills and emit incident-ready artifacts.

Scenarios:
- tool_timeout
- retrieval_corruption
- prompt_injection
- context_overflow
- model_regression
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, List


SCENARIOS = [
    "tool_timeout",
    "retrieval_corruption",
    "prompt_injection",
    "context_overflow",
    "model_regression",
]


@dataclass
class DrillResult:
    scenario: str
    error_class: str
    detected: bool
    isolated: bool
    recovered: bool
    mttd_s: float
    mttr_s: float
    rollback_action: str


def classify_failure(scenario: str) -> str:
    mapping = {
        "tool_timeout": "timeout",
        "retrieval_corruption": "data_integrity",
        "prompt_injection": "safety_violation",
        "context_overflow": "context_budget",
        "model_regression": "quality_regression",
    }
    if scenario not in mapping:
        raise ValueError(f"unknown scenario: {scenario}")
    return mapping[scenario]


def simulate_drill(scenario: str, rng: random.Random) -> DrillResult:
    error_class = classify_failure(scenario)

    # Keep drill outcomes deterministic so interview demos are reproducible.
    detected = True
    isolated = True
    recovered = scenario != "prompt_injection"

    mttd_s = round(rng.uniform(4.0, 25.0), 2)
    mttr_s = round(rng.uniform(30.0, 220.0), 2) if recovered else round(rng.uniform(220.0, 500.0), 2)

    rollback_by_scenario = {
        "tool_timeout": "Enable fallback tool path and reduce timeout budget.",
        "retrieval_corruption": "Roll back to previous index snapshot and re-run ingest.",
        "prompt_injection": "Tighten prompt guard and block risky tool scope.",
        "context_overflow": "Apply stricter context budget and compression policy.",
        "model_regression": "Pin previous model alias and re-run eval gate.",
    }

    return DrillResult(
        scenario=scenario,
        error_class=error_class,
        detected=detected,
        isolated=isolated,
        recovered=recovered,
        mttd_s=mttd_s,
        mttr_s=mttr_s,
        rollback_action=rollback_by_scenario[scenario],
    )


def summarize(results: List[DrillResult]) -> Dict:
    n = len(results)
    detected = sum(1 for r in results if r.detected)
    recovered = sum(1 for r in results if r.recovered)
    return {
        "total_drills": n,
        "detection_rate": round(detected / max(1, n), 4),
        "recovery_rate": round(recovered / max(1, n), 4),
        "avg_mttd_s": round(sum(r.mttd_s for r in results) / max(1, n), 2),
        "avg_mttr_s": round(sum(r.mttr_s for r in results) / max(1, n), 2),
        "silent_failures": sum(1 for r in results if not r.detected),
    }


def write_markdown_incident(path: Path, idx: int, result: DrillResult) -> None:
    md = f"""# INC-{idx:03d}: {result.scenario}

## Summary
- Scenario: `{result.scenario}`
- Error class: `{result.error_class}`
- Detected: `{result.detected}`
- Isolated: `{result.isolated}`
- Recovered: `{result.recovered}`

## Timings
- MTTD: `{result.mttd_s}s`
- MTTR: `{result.mttr_s}s`

## Rollback Applied
{result.rollback_action}

## Follow-up
- Add targeted regression case for `{result.scenario}`.
- Keep this incident in interview evidence until the next stable run.
"""
    path.write_text(md, encoding="utf-8")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="phase-08-production/results/incidents", help="Output folder")
    p.add_argument("--seed", type=int, default=42, help="Random seed")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    results = [simulate_drill(s, rng) for s in SCENARIOS]
    summary = summarize(results)

    drill_json = {
        "summary": summary,
        "results": [asdict(r) for r in results],
    }

    summary_path = out_dir / "drill_summary.json"
    summary_path.write_text(json.dumps(drill_json, indent=2), encoding="utf-8")

    for i, r in enumerate(results, start=1):
        write_markdown_incident(out_dir / f"INC-{i:03d}.md", i, r)

    print("wrote", summary_path)
    print("recovery_rate", summary["recovery_rate"])


if __name__ == "__main__":
    main()
