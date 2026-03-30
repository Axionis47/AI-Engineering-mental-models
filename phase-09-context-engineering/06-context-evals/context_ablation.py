"""
Context ablation evaluation.

Metrics:
- success_rate
- faithfulness_proxy
- token_cost
- latency_ms
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Dict, List, Tuple


DOCS = [
    "Phase 3 asks: How do agents act? Tools make them grounded.",
    "Phase 4 asks: How do agents plan? Planning is thinking before acting.",
    "Phase 7 evals quantify task completion, tool selection, and failure modes.",
    "Phase 8 production covers reliability, observability, cost, and safety.",
    "Phase 9 context engineering includes budgeting, retrieval, compression, and assembly.",
]

CASES = [
    {"id": "c01", "question": "What is the key question of Phase 3?", "expected": "How do agents act"},
    {"id": "c02", "question": "What is the key question of Phase 4?", "expected": "How do agents plan"},
    {"id": "c03", "question": "What do evals quantify in Phase 7?", "expected": "task completion"},
    {"id": "c04", "question": "Name one production concern in Phase 8.", "expected": "reliability"},
    {"id": "c05", "question": "What does context engineering include?", "expected": "budgeting"},
    {"id": "c06", "question": "Which phase focuses on observability?", "expected": "Phase 8"},
]


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def score_doc(question: str, doc: str) -> int:
    q = set(re.findall(r"[a-z]+", question.lower()))
    d = set(re.findall(r"[a-z]+", doc.lower()))
    score = len(q & d)
    phase_q = re.search(r"phase\s+(\d+)", question.lower())
    phase_d = re.search(r"phase\s+(\d+)", doc.lower())
    if phase_q and phase_d and phase_q.group(1) == phase_d.group(1):
        score += 6
    return score


def retrieve(question: str, k: int) -> List[str]:
    return sorted(DOCS, key=lambda d: score_doc(question, d), reverse=True)[:k]


def run_mode(question: str, mode: str) -> Tuple[str, str, int, float]:
    start = time.perf_counter()

    if mode == "no_context":
        context = ""
        answer = "I am not sure from current context."
    elif mode == "static_context":
        context = "\n".join(DOCS)
        answer = DOCS[0]
    elif mode == "pull_context_on_demand":
        chunks = retrieve(question, k=1)
        context = "\n".join(chunks)
        answer = chunks[0] if chunks else "I am not sure."
    else:
        raise ValueError(f"unknown mode: {mode}")

    latency_ms = round((time.perf_counter() - start) * 1000, 4)
    token_cost = estimate_tokens(context)
    return answer, context, token_cost, latency_ms


def eval_mode(mode: str) -> Dict:
    rows = []
    for case in CASES:
        answer, context, token_cost, latency_ms = run_mode(case["question"], mode)

        success = int(case["expected"].lower() in answer.lower())
        # Faithfulness proxy: if answer terms are present in context, it is likely grounded.
        faithful = int(all(tok in context.lower() for tok in re.findall(r"[a-z]+", case["expected"].lower())[:2]))

        rows.append(
            {
                "id": case["id"],
                "mode": mode,
                "success": success,
                "faithful": faithful,
                "token_cost": token_cost,
                "latency_ms": latency_ms,
            }
        )

    n = len(rows)
    return {
        "mode": mode,
        "cases": n,
        "success_rate": round(sum(r["success"] for r in rows) / n, 4),
        "faithfulness_proxy": round(sum(r["faithful"] for r in rows) / n, 4),
        "token_cost": round(sum(r["token_cost"] for r in rows) / n, 4),
        "latency_ms": round(sum(r["latency_ms"] for r in rows) / n, 4),
        "rows": rows,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, help="Output JSON path")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    modes = ["no_context", "static_context", "pull_context_on_demand"]
    report = {
        "summary": [eval_mode(mode) for mode in modes],
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("wrote", out_path)
    for item in report["summary"]:
        print(item["mode"], "success_rate", item["success_rate"], "token_cost", item["token_cost"])


if __name__ == "__main__":
    main()
