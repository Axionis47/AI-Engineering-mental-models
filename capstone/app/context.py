"""
Context assembly with a fixed budget.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Block:
    name: str
    text: str
    priority: int


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def assemble(blocks: List[Block], max_tokens: int = 1800) -> str:
    # sort by priority then size
    ordered = sorted(blocks, key=lambda b: (b.priority, estimate_tokens(b.text)))
    used = 0
    kept: List[str] = []

    for b in ordered:
        t = estimate_tokens(b.text)
        if used + t > max_tokens:
            continue
        kept.append(f"## {b.name}\n{b.text}")
        used += t

    return "\n\n".join(kept)
