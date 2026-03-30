"""
Failure injection for chaos testing.

Wrap a tool call and randomly inject latency or failures.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time
from typing import Callable

from tools.real_tools import ToolResult


@dataclass
class FailureConfig:
    failure_rate: float = 0.1
    timeout_rate: float = 0.05
    extra_latency_ms: int = 250


def inject(tool_fn: Callable[..., ToolResult], config: FailureConfig) -> Callable[..., ToolResult]:
    rng = random.Random(0)

    def wrapper(*args, **kwargs) -> ToolResult:
        if rng.random() < config.timeout_rate:
            time.sleep(config.extra_latency_ms / 1000.0)
            return ToolResult(tool_fn.__name__, False, "", config.extra_latency_ms, "timeout")

        if rng.random() < config.failure_rate:
            return ToolResult(tool_fn.__name__, False, "", 0.0, "injected_failure")

        result = tool_fn(*args, **kwargs)
        if config.extra_latency_ms > 0:
            time.sleep(config.extra_latency_ms / 1000.0)
            result.latency_ms += config.extra_latency_ms
        return result

    return wrapper
