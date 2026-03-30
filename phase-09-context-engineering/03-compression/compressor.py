"""
Compression demo.

Shows naive truncation vs summary-style compression.
"""

from typing import List


def truncate(text: str, max_words: int) -> str:
    words = text.split()
    return " ".join(words[:max_words])


def compress(text: str, max_words: int) -> str:
    # keep first sentence and bullet-like lines if present
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    first = lines[0] if lines else text
    bullets = [l for l in lines if l.startswith("-")]

    combined = [first] + bullets
    return truncate(" ".join(combined), max_words)


def main() -> None:
    text = (
        "Phase 3 asks how agents act.\n"
        "- Tools ground agents in reality.\n"
        "- Tool schemas affect tool selection.\n"
        "- Error handling prevents failures.\n"
        "Extra details about framework choices and tradeoffs."
    )

    print("original:\n", text)
    print("\ntruncate:\n", truncate(text, 12))
    print("\ncompress:\n", compress(text, 12))


if __name__ == "__main__":
    main()
