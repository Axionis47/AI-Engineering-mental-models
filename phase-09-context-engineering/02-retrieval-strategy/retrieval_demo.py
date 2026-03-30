"""
Retrieval demo with naive keyword matching vs synonym-aware matching.
"""

import re
from typing import Dict, List, Tuple

DOCS: List[Dict[str, str]] = [
    {"id": "d1", "text": "Phase 3 asks: What makes agents act? Tools make them grounded."},
    {"id": "d2", "text": "Phase 4 focuses on planning and execute steps."},
    {"id": "d3", "text": "Phase 2 is about memory and context."},
]

SYNONYMS = {
    "act": ["do", "execute"],
    "agents": ["agent", "assistant"],
    "tools": ["tool", "api"],
    "assistants": ["agents", "agent"],
    "execute": ["act", "do"],
}


def tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z]+", text.lower())


def expand(tokens: List[str]) -> List[str]:
    expanded = set(tokens)
    for t in tokens:
        for s in SYNONYMS.get(t, []):
            expanded.add(s)
    return list(expanded)


def score(doc: str, query_tokens: List[str]) -> int:
    d = tokenize(doc)
    return sum(1 for t in query_tokens if t in d)


def retrieve(query: str, use_synonyms: bool = False) -> Tuple[str, int]:
    tokens = tokenize(query)
    if use_synonyms:
        tokens = expand(tokens)

    best = ("", -1)
    for doc in DOCS:
        s = score(doc["text"], tokens)
        if s > best[1]:
            best = (doc["id"], s)
    return best


def main() -> None:
    query = "How do assistants execute?"

    naive = retrieve(query, use_synonyms=False)
    smart = retrieve(query, use_synonyms=True)

    print("query:", query)
    print("naive best:", naive)
    print("smart best:", smart)


if __name__ == "__main__":
    main()
