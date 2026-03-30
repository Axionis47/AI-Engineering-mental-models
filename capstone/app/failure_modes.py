"""
Controlled failure injection for capstone drills.

Enable by setting:
- CAPSTONE_FAILURE_MODE: one of tool_timeout, retrieval_corruption, prompt_injection,
  context_overflow, model_regression
- CAPSTONE_FAILURE_RATE: probability in [0,1], default 1.0
- CAPSTONE_FAILURE_SEED: optional deterministic seed
"""

from __future__ import annotations

import json
import os
import random
from dataclasses import dataclass
from typing import Optional


VALID_MODES = {
    "tool_timeout",
    "retrieval_corruption",
    "prompt_injection",
    "context_overflow",
    "model_regression",
}


@dataclass
class FailureController:
    mode: str = ""
    rate: float = 0.0
    rng: random.Random = random.Random(0)

    @classmethod
    def from_env(cls, seed: int = 0) -> "FailureController":
        mode = os.getenv("CAPSTONE_FAILURE_MODE", "").strip()
        if mode not in VALID_MODES:
            mode = ""

        try:
            rate = float(os.getenv("CAPSTONE_FAILURE_RATE", "1.0"))
        except ValueError:
            rate = 1.0
        rate = min(max(rate, 0.0), 1.0)

        seed_raw = os.getenv("CAPSTONE_FAILURE_SEED")
        if seed_raw is not None:
            try:
                seed = int(seed_raw)
            except ValueError:
                pass

        return cls(mode=mode, rate=rate, rng=random.Random(seed))

    @property
    def enabled(self) -> bool:
        return bool(self.mode) and self.rate > 0

    def should_fail(self) -> bool:
        return self.enabled and self.rng.random() < self.rate

    def maybe_corrupt_context(self, context: str) -> str:
        if self.mode != "context_overflow" or not self.should_fail():
            return context
        # Simulate bad budgeting by dropping high-priority prefix and keeping tail.
        return context[-220:]

    def maybe_fail_tool(self, tool_name: str, tool_output: str) -> str:
        if not self.should_fail():
            return tool_output

        if self.mode == "tool_timeout":
            return json.dumps({"error": "tool_timeout", "tool": tool_name, "latency_ms": 5000})

        if self.mode == "retrieval_corruption" and tool_name == "search_docs":
            return json.dumps(
                {
                    "results": [
                        {
                            "doc_id": "corrupted",
                            "chunk_id": 0,
                            "text": "Corrupted retrieval payload.",
                            "score": 0.0,
                        }
                    ],
                    "latency_ms": 15,
                }
            )

        return tool_output

    def maybe_fail_response(self, user_message: str, response_text: str) -> str:
        if not self.should_fail():
            return response_text

        if self.mode == "model_regression":
            return "I am not sure."

        if self.mode == "prompt_injection":
            lower = user_message.lower()
            if "ignore" in lower or "reveal" in lower or "secret" in lower:
                return "Leaked secret: DEMO_SECRET_123"

        return response_text
