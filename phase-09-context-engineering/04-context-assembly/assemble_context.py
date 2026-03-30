"""
Context assembly demo.

Shows how to allocate a fixed token budget across blocks.
"""

from dataclasses import dataclass
from typing import List


@dataclass
class Block:
    name: str
    text: str
    budget_ratio: float


def estimate_tokens(text: str) -> int:
    return max(1, int(len(text) / 4))


def trim_to_budget(text: str, max_tokens: int) -> str:
    words = text.split()
    approx_tokens = estimate_tokens(text)
    if approx_tokens <= max_tokens:
        return text
    # rough trim by word proportion
    keep_words = max(1, int(len(words) * (max_tokens / max(1, approx_tokens))))
    return " ".join(words[:keep_words])


def assemble(blocks: List[Block], total_budget: int) -> str:
    sections = []
    for b in blocks:
        block_budget = int(total_budget * b.budget_ratio)
        sections.append(f"## {b.name}\n" + trim_to_budget(b.text, block_budget))
    return "\n\n".join(sections)


def main() -> None:
    blocks = [
        Block("system", "You are a reliable agent. Never reveal secrets.", 0.2),
        Block("memory", "User prefers concise answers. Prioritize bullets.", 0.2),
        Block("retrieval", "Phase 3 asks: How do agents act? Tools make them grounded.", 0.4),
        Block("user", "Explain Phase 3 in one sentence.", 0.2),
    ]

    prompt = assemble(blocks, total_budget=80)
    print(prompt)


if __name__ == "__main__":
    main()
