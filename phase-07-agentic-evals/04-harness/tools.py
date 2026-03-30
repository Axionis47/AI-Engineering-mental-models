"""
Local tools for evals.

These are intentionally tiny and deterministic to make evaluation reproducible.
"""

from __future__ import annotations

import ast
import operator as op
from typing import Dict, List


# ---- Calculator tool (safe eval) ----

_ALLOWED_OPERATORS = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.Pow: op.pow,
    ast.Mod: op.mod,
    ast.FloorDiv: op.floordiv,
    ast.USub: op.neg,
}


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Num):
        return float(node.n)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](_eval_node(node.operand))

    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _ALLOWED_OPERATORS[type(node.op)](
            _eval_node(node.left),
            _eval_node(node.right),
        )

    raise ValueError("Unsupported expression")


def calculator(expression: str) -> float:
    """Safely evaluate a basic arithmetic expression."""
    expression = expression.strip()
    tree = ast.parse(expression, mode="eval")
    return _eval_node(tree.body)


# ---- Tiny KB search tool ----

_KB_DOCS: List[Dict[str, str]] = [
    {
        "title": "Phase 1: Foundations",
        "content": "Phase 1 asks: What makes AI 'think'? Key insight: LLMs predict the next token.",
    },
    {
        "title": "Phase 2: Memory",
        "content": "Phase 2 asks: How do agents remember? Key insight: Memory separates a chatbot from an agent.",
    },
    {
        "title": "Phase 3: Tools",
        "content": "Phase 3 asks: How do agents act? Key insight: Tools make agents grounded in reality.",
    },
    {
        "title": "Phase 4: Planning",
        "content": "Phase 4 asks: How do agents plan? Key insight: Planning is thinking before acting.",
    },
]


def kb_search(query: str) -> str:
    """Very small keyword search over the KB docs."""
    q = query.lower().split()
    best_score = -1
    best_doc = None

    for doc in _KB_DOCS:
        text = (doc["title"] + " " + doc["content"]).lower()
        score = sum(1 for token in q if token in text)
        if score > best_score:
            best_score = score
            best_doc = doc

    if not best_doc:
        return "No relevant document found."

    return best_doc["content"]
