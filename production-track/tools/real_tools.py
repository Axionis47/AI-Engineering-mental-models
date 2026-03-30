"""
Real tool wrappers with timeouts and error handling.

These use local system resources to stay deterministic and safe.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
import subprocess
import time
from typing import Any, Dict, Tuple


@dataclass
class ToolResult:
    name: str
    ok: bool
    output: str
    latency_ms: float
    error: str | None = None


def _timer() -> float:
    return time.perf_counter()


def file_read(path: str) -> ToolResult:
    start = _timer()
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = f.read()
        return ToolResult("file_read", True, data, (time.perf_counter() - start) * 1000)
    except Exception as e:
        return ToolResult("file_read", False, "", (time.perf_counter() - start) * 1000, str(e))


def file_write(path: str, content: str) -> ToolResult:
    start = _timer()
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return ToolResult("file_write", True, "ok", (time.perf_counter() - start) * 1000)
    except Exception as e:
        return ToolResult("file_write", False, "", (time.perf_counter() - start) * 1000, str(e))


def shell(cmd: str, timeout_s: float = 2.0) -> ToolResult:
    start = _timer()
    try:
        completed = subprocess.run(
            cmd,
            shell=True,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout_s,
            env=os.environ.copy(),
        )
        output = completed.stdout.strip() or completed.stderr.strip()
        ok = completed.returncode == 0
        return ToolResult("shell", ok, output, (time.perf_counter() - start) * 1000)
    except Exception as e:
        return ToolResult("shell", False, "", (time.perf_counter() - start) * 1000, str(e))


def json_parse(text: str) -> ToolResult:
    start = _timer()
    try:
        obj = json.loads(text)
        return ToolResult("json_parse", True, json.dumps(obj), (time.perf_counter() - start) * 1000)
    except Exception as e:
        return ToolResult("json_parse", False, "", (time.perf_counter() - start) * 1000, str(e))


def calculator(expr: str) -> ToolResult:
    start = _timer()
    try:
        # Safe eval of arithmetic expressions
        allowed = set("0123456789+-*/(). ")
        if any(c not in allowed for c in expr):
            raise ValueError("Unsupported characters")
        value = eval(expr, {"__builtins__": {}}, {})
        return ToolResult("calculator", True, str(value), (time.perf_counter() - start) * 1000)
    except Exception as e:
        return ToolResult("calculator", False, "", (time.perf_counter() - start) * 1000, str(e))
