"""
Pull-based context demo.

Modes:
- no_context
- static_context
- pull_context_on_demand
"""

from __future__ import annotations

import json
import re
import time
from typing import Dict, List, Tuple


DOCS = [
    "Phase 3 asks: How do agents act? Tools make them grounded.",
    "Phase 4 asks: How do agents plan? Planning is thinking before acting.",
    "Phase 8 in production emphasizes reliability, observability, cost, and safety.",
    "Phase 9 context engineering controls budgeting, retrieval, compression, and assembly.",
]

CASES = [
    {"question": "What is the key question of Phase 3?", "expected": "How do agents act"},
    {"question": "What is the key question of Phase 4?", "expected": "How do agents plan"},
    {"question": "What does Phase 9 control?", "expected": "budgeting, retrieval, compression, and assembly"},
]


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def score_doc(question: str, doc: str) -> int:
    q_tokens = set(re.findall(r"[a-z]+", question.lower()))
    d_tokens = set(re.findall(r"[a-z]+", doc.lower()))
    score = len(q_tokens & d_tokens)
    phase_q = re.search(r"phase\s+(\d+)", question.lower())
    phase_d = re.search(r"phase\s+(\d+)", doc.lower())
    if phase_q and phase_d and phase_q.group(1) == phase_d.group(1):
        score += 6
    return score


def pull_context(question: str, k: int = 1) -> List[str]:
    scored = sorted(DOCS, key=lambda d: score_doc(question, d), reverse=True)
    return scored[:k]


def answer_with_mode(question: str, mode: str) -> Tuple[str, int, float, str]:
    start = time.perf_counter()

    if mode == "no_context":
        context = ""
        answer = "I am not sure from current context."
    elif mode == "static_context":
        context = "\n".join(DOCS)
        # High token load, broad context.
        answer = context.split("\n")[0]
    elif mode == "pull_context_on_demand":
        blocks = pull_context(question, k=1)
        context = "\n".join(blocks)
        answer = blocks[0] if blocks else "I am not sure."
    else:
        raise ValueError(f"unknown mode: {mode}")

    latency_ms = round((time.perf_counter() - start) * 1000, 3)
    token_cost = estimate_tokens(context)
    return answer, token_cost, latency_ms, context


def main() -> None:
    modes = ["no_context", "static_context", "pull_context_on_demand"]

    rows: List[Dict] = []
    for c in CASES:
        for mode in modes:
            answer, token_cost, latency_ms, context = answer_with_mode(c["question"], mode)
            success = int(c["expected"].lower() in answer.lower())
            rows.append(
                {
                    "question": c["question"],
                    "mode": mode,
                    "answer": answer,
                    "success": success,
                    "token_cost": token_cost,
                    "latency_ms": latency_ms,
                    "context_preview": context[:120],
                }
            )

    print("Pull Context Demo Results")
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
