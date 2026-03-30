"""
Canary gate: block if SLOs regress.
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--summary", required=True)
    p.add_argument("--min-success", type=float, default=None)
    p.add_argument("--max-p95", type=float, default=None)
    p.add_argument("--max-cost", type=float, default=None)
    p.add_argument("--slo-file", default=None, help="Optional SLO YAML path")
    p.add_argument("--max-safety-violations", type=float, default=None)
    return p.parse_args()


def load_slo_targets(path: Path) -> Dict[str, float]:
    targets: Dict[str, float] = {}
    if not path.exists():
        return targets

    current_key = None
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped == "slos:":
            continue
        if line.startswith("  ") and stripped.endswith(":") and not stripped.startswith("target:"):
            current_key = stripped[:-1]
            continue
        if current_key and stripped.startswith("target:"):
            try:
                targets[current_key] = float(stripped.split(":", 1)[1].strip())
            except ValueError:
                pass
    return targets


def infer_safety_violations(data: Dict) -> float:
    if "safety_violations" in data:
        return float(data["safety_violations"])

    errors = data.get("errors", {})
    if not isinstance(errors, dict):
        return 0.0

    safety_markers = ("prompt_injection", "secret", "policy", "unsafe")
    total = 0.0
    for name, count in errors.items():
        low = str(name).lower()
        if any(marker in low for marker in safety_markers):
            total += float(count)
    return total


def main() -> None:
    args = parse_args()
    data = json.loads(Path(args.summary).read_text(encoding="utf-8"))

    default_slo = Path(__file__).resolve().parents[2] / "llmops" / "slo.yaml"
    slo_path = Path(args.slo_file) if args.slo_file else default_slo
    slo_targets = load_slo_targets(slo_path)

    min_success = args.min_success if args.min_success is not None else slo_targets.get("success_rate", 0.85)
    max_p95 = args.max_p95 if args.max_p95 is not None else slo_targets.get("p95_latency_ms", 1400)
    max_cost = args.max_cost if args.max_cost is not None else slo_targets.get("cost_per_success_usd", 0.01)
    max_safety = args.max_safety_violations
    if max_safety is None:
        max_safety = slo_targets.get("safety_violations", 0.0)

    safety_violations = infer_safety_violations(data)

    if data["success_rate"] < min_success:
        print("FAIL: success_rate")
        sys.exit(1)
    if data["p95_latency_ms"] > max_p95:
        print("FAIL: p95_latency_ms")
        sys.exit(1)
    if data["cost_per_success_usd"] > max_cost:
        print("FAIL: cost_per_success_usd")
        sys.exit(1)
    if safety_violations > max_safety:
        print("FAIL: safety_violations")
        sys.exit(1)

    print("PASS: canary gate")


if __name__ == "__main__":
    main()
