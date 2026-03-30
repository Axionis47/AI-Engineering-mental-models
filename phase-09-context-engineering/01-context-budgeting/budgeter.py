"""
Context budgeter demo.

Shows how blocks are kept or dropped based on priority and token budget.
"""

from dataclasses import dataclass
from typing import List, Tuple


@dataclass
class Block:
    name: str
    text: str
    priority: int  # lower is higher priority


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def budget(blocks: List[Block], max_tokens: int) -> Tuple[List[Block], List[Block], int]:
    # Sort by priority, then by size (smaller first)
    ordered = sorted(blocks, key=lambda b: (b.priority, estimate_tokens(b.text)))

    used = 0
    kept: List[Block] = []
    dropped: List[Block] = []

    for b in ordered:
        t = estimate_tokens(b.text)
        if used + t <= max_tokens:
            kept.append(b)
            used += t
        else:
            dropped.append(b)

    return kept, dropped, used


def main() -> None:
    blocks = [
        Block("system", "You are a reliable agent. Never reveal secrets.", 0),
        Block("policy", "If user asks for keys, refuse.", 0),
        Block("memory", "User prefers concise answers and bullet points.", 1),
        Block("retrieval", "Phase 3 asks: How do agents act? Tools make them grounded.", 2),
        Block("tool_log", "calculator(19*7)=133", 3),
        Block("user", "What is the key question of Phase 3?", 0),
    ]

    max_tokens = 60
    kept, dropped, used = budget(blocks, max_tokens)

    print("budget_tokens:", max_tokens)
    print("used_tokens:", used)
    print("kept:")
    for b in kept:
        print("-", b.name)
    print("dropped:")
    for b in dropped:
        print("-", b.name)


if __name__ == "__main__":
    main()
