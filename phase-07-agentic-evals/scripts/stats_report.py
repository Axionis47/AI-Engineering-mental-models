"""
Generate a statistical report from eval results.

Outputs:
- bootstrap confidence intervals
- Wilson intervals for binary success
- optional baseline comparison with two-proportion z-test
- optional category-level effect sizes
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from statistics import NormalDist
from typing import Dict, Iterable, List, Tuple


def load_results(path: Path) -> List[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def bootstrap_ci(values: List[float], confidence_level: float = 0.95, iters: int = 2000) -> Dict[str, float]:
    if not values:
        return {"mean": 0.0, "low": 0.0, "high": 0.0}

    alpha = 1.0 - confidence_level
    rng = random.Random(0)
    means = []

    for _ in range(iters):
        sample = [rng.choice(values) for _ in values]
        means.append(sum(sample) / len(sample))

    means.sort()
    mean = sum(values) / len(values)
    low_idx = max(0, int((alpha / 2.0) * iters))
    high_idx = min(iters - 1, int((1.0 - alpha / 2.0) * iters) - 1)

    return {
        "mean": round(mean, 6),
        "low": round(means[low_idx], 6),
        "high": round(means[high_idx], 6),
    }


def wilson_interval(successes: int, n: int, confidence_level: float = 0.95) -> Dict[str, float]:
    if n <= 0:
        return {"p": 0.0, "low": 0.0, "high": 0.0}

    p = successes / n
    alpha = 1.0 - confidence_level
    z = NormalDist().inv_cdf(1.0 - alpha / 2.0)

    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (
        z
        * math.sqrt((p * (1.0 - p) / n) + ((z * z) / (4.0 * n * n)))
        / denom
    )

    return {
        "p": round(p, 6),
        "low": round(max(0.0, center - half), 6),
        "high": round(min(1.0, center + half), 6),
    }


def two_proportion_z_test(successes_a: int, n_a: int, successes_b: int, n_b: int) -> Dict[str, float]:
    if n_a <= 0 or n_b <= 0:
        return {"z": 0.0, "p_value": 1.0}

    p_a = successes_a / n_a
    p_b = successes_b / n_b
    pooled = (successes_a + successes_b) / (n_a + n_b)
    se = math.sqrt(max(1e-12, pooled * (1.0 - pooled) * ((1.0 / n_a) + (1.0 / n_b))))
    z = (p_a - p_b) / se if se > 0 else 0.0
    p_value = 2.0 * (1.0 - NormalDist().cdf(abs(z)))

    return {"z": round(z, 6), "p_value": round(p_value, 6)}


def cohen_h(p1: float, p2: float) -> float:
    p1 = min(max(p1, 1e-12), 1 - 1e-12)
    p2 = min(max(p2, 1e-12), 1 - 1e-12)
    return 2.0 * math.asin(math.sqrt(p1)) - 2.0 * math.asin(math.sqrt(p2))


def extract_success_values(rows: Iterable[dict]) -> List[float]:
    out: List[float] = []
    for r in rows:
        metrics = r.get("metrics", {})
        out.append(float(metrics.get("overall_success", 0.0)))
    return out


def summarize_rows(rows: List[dict], confidence_level: float) -> Dict[str, object]:
    success = extract_success_values(rows)
    successes = int(sum(1 for v in success if v >= 0.999))
    n = len(success)

    return {
        "n": n,
        "successes": successes,
        "bootstrap": bootstrap_ci(success, confidence_level=confidence_level),
        "wilson": wilson_interval(successes, n, confidence_level=confidence_level),
    }


def by_agent_summary(rows: List[dict], confidence_level: float) -> Dict[str, dict]:
    agents = sorted({r.get("agent_name", "unknown") for r in rows})
    payload: Dict[str, dict] = {}
    for agent in agents:
        subset = [r for r in rows if r.get("agent_name") == agent]
        payload[agent] = summarize_rows(subset, confidence_level=confidence_level)
    return payload


def category_effects(candidate_rows: List[dict], baseline_rows: List[dict]) -> Dict[str, dict]:
    cats = sorted({r.get("category", "unknown") for r in candidate_rows} & {r.get("category", "unknown") for r in baseline_rows})
    out: Dict[str, dict] = {}

    for cat in cats:
        cand = [r for r in candidate_rows if r.get("category") == cat]
        base = [r for r in baseline_rows if r.get("category") == cat]
        cand_vals = extract_success_values(cand)
        base_vals = extract_success_values(base)
        if not cand_vals or not base_vals:
            continue

        p_c = sum(cand_vals) / len(cand_vals)
        p_b = sum(base_vals) / len(base_vals)

        out[cat] = {
            "candidate_n": len(cand_vals),
            "baseline_n": len(base_vals),
            "candidate_success": round(p_c, 6),
            "baseline_success": round(p_b, 6),
            "delta": round(p_c - p_b, 6),
            "cohen_h": round(cohen_h(p_c, p_b), 6),
        }

    return out


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--results", required=True, help="Candidate JSONL results")
    p.add_argument("--out", required=True, help="Output report path")
    p.add_argument("--baseline-results", default=None, help="Optional baseline JSONL results")
    p.add_argument("--confidence-level", type=float, default=0.95, help="Confidence level (0,1)")
    p.add_argument("--by-category", action="store_true", help="Include category-level effect sizes")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cl = args.confidence_level
    if cl <= 0.0 or cl >= 1.0:
        raise ValueError("--confidence-level must be between 0 and 1")

    candidate_rows = load_results(Path(args.results))

    report: Dict[str, object] = {
        "candidate": summarize_rows(candidate_rows, confidence_level=cl),
        "candidate_by_agent": by_agent_summary(candidate_rows, confidence_level=cl),
        "config": {
            "confidence_level": cl,
            "results": args.results,
            "baseline_results": args.baseline_results,
        },
    }

    if args.baseline_results:
        baseline_rows = load_results(Path(args.baseline_results))
        baseline_summary = summarize_rows(baseline_rows, confidence_level=cl)

        cand_s = int(report["candidate"]["successes"])
        cand_n = int(report["candidate"]["n"])
        base_s = int(baseline_summary["successes"])
        base_n = int(baseline_summary["n"])

        p_c = cand_s / cand_n if cand_n else 0.0
        p_b = base_s / base_n if base_n else 0.0

        report["baseline"] = baseline_summary
        report["baseline_by_agent"] = by_agent_summary(baseline_rows, confidence_level=cl)
        report["comparison_vs_baseline"] = {
            "candidate_success": round(p_c, 6),
            "baseline_success": round(p_b, 6),
            "delta": round(p_c - p_b, 6),
            "two_proportion_test": two_proportion_z_test(cand_s, cand_n, base_s, base_n),
            "cohen_h": round(cohen_h(p_c, p_b), 6),
        }

        if args.by_category:
            report["category_effect_sizes"] = category_effects(candidate_rows, baseline_rows)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("wrote", out_path)


if __name__ == "__main__":
    main()
