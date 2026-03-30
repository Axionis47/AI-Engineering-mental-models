"""
Tool registry for the capstone agent.
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, Any
from pathlib import Path

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from capstone.rag.retrieve import search


TOOLS = [
    {
        "name": "search_docs",
        "description": "Search OrbitOps docs for relevant passages.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 5},
            },
            "required": ["query"],
        },
    },
    {
        "name": "read_doc",
        "description": "Read a full document by doc_id (product, api, security, operations, release_notes, faq).",
        "input_schema": {
            "type": "object",
            "properties": {"doc_id": {"type": "string"}},
            "required": ["doc_id"],
        },
    },
    {
        "name": "calculator",
        "description": "Evaluate a math expression.",
        "input_schema": {
            "type": "object",
            "properties": {"expression": {"type": "string"}},
            "required": ["expression"],
        },
    },
    {
        "name": "get_date",
        "description": "Return current date and time.",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": [],
        },
    },
]


def execute_tool(name: str, tool_input: Dict[str, Any]) -> str:
    start = time.perf_counter()

    if name == "search_docs":
        query = tool_input.get("query", "")
        top_k = int(tool_input.get("top_k", 3))
        results = search(query, top_k=top_k)
        payload = [
            {
                "doc_id": r["doc_id"],
                "chunk_id": r["chunk_id"],
                "text": r["text"],
                "score": r["score"],
            }
            for r in results
        ]
        return json.dumps({"results": payload, "latency_ms": _elapsed(start)}, indent=2)

    if name == "read_doc":
        doc_id = tool_input.get("doc_id", "")
        doc_path = Path(__file__).resolve().parents[1] / "docs" / f"{doc_id}.md"
        if not doc_path.exists():
            return json.dumps({"error": f"doc not found: {doc_id}", "latency_ms": _elapsed(start)})
        return json.dumps({"doc_id": doc_id, "content": doc_path.read_text(), "latency_ms": _elapsed(start)})

    if name == "calculator":
        expr = tool_input.get("expression", "")
        try:
            allowed = set("0123456789+-*/(). ")
            if any(c not in allowed for c in expr):
                raise ValueError("unsupported characters")
            value = eval(expr, {"__builtins__": {}}, {})
            return json.dumps({"result": value, "expression": expr, "latency_ms": _elapsed(start)})
        except Exception as e:
            return json.dumps({"error": str(e), "expression": expr, "latency_ms": _elapsed(start)})

    if name == "get_date":
        import datetime
        now = datetime.datetime.now()
        return json.dumps({"date": now.strftime("%Y-%m-%d"), "time": now.strftime("%H:%M:%S"), "latency_ms": _elapsed(start)})

    return json.dumps({"error": f"unknown tool: {name}", "latency_ms": _elapsed(start)})


def _elapsed(start: float) -> float:
    return round((time.perf_counter() - start) * 1000, 2)
