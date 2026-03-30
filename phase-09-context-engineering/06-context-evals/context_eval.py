"""
Context eval demo.

Simulates answers with and without retrieval context.
"""

import re
from typing import Dict, List

DOCS = {
    "phase3": "Phase 3 asks: How do agents act? Tools make them grounded.",
    "phase4": "Phase 4 asks: How do agents plan? Planning is thinking before acting.",
}

CASES = [
    {"id": "c1", "question": "What is the key question of Phase 3?", "expected": "How do agents act"},
    {"id": "c2", "question": "What is the key question of Phase 4?", "expected": "How do agents plan"},
]


def retrieve(question: str) -> str:
    q = question.lower()
    if "phase 3" in q:
        return DOCS["phase3"]
    if "phase 4" in q:
        return DOCS["phase4"]
    return ""


def answer(question: str, use_context: bool) -> str:
    if use_context:
        ctx = retrieve(question)
        return ctx
    return "I am not sure."


def score(answer_text: str, expected: str) -> int:
    return 1 if expected.lower() in answer_text.lower() else 0


def main() -> None:
    for mode in ["no_context", "with_context"]:
        total = 0
        correct = 0
        for c in CASES:
            ans = answer(c["question"], use_context=(mode == "with_context"))
            correct += score(ans, c["expected"])
            total += 1
        print(mode, "success_rate=", round(correct / total, 2))


if __name__ == "__main__":
    main()
