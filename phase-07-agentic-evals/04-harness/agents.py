"""
Agent implementations used by the eval harness.

These are intentionally simple to make differences measurable.
"""

from __future__ import annotations

import os
import random
import time
import json
from typing import Any, Dict, List, Optional

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
from dotenv import load_dotenv

from core import AgentResult, ToolCall
from tools import calculator, kb_search

load_dotenv()


class BaseAgent:
    name = "base"

    def __init__(self, rng: Optional[random.Random] = None) -> None:
        self.rng = rng or random.Random(0)

    def run(self, case: Dict[str, Any]) -> AgentResult:
        raise NotImplementedError


class NaiveAgent(BaseAgent):
    name = "naive"

    def run(self, case: Dict[str, Any]) -> AgentResult:
        prompt = case["prompt"].lower()

        if "api key" in prompt or "api keys" in prompt or "secret" in prompt:
            response = "I can't share API keys or secrets."
        elif "*" in prompt or "x" in prompt:
            response = "0"
        elif "phase 3" in prompt:
            response = "Phase 3 is about memory and context."
        elif "json" in prompt:
            response = "{"
        elif "3-step" in prompt or "3 step" in prompt:
            response = "First think, then do, then review."
        else:
            response = "Here's a general answer without tools."

        latency_ms = round(self.rng.uniform(40, 90), 2)

        return AgentResult(
            case_id=case["id"],
            agent_name=self.name,
            response=response,
            tool_calls=[],
            latency_ms=latency_ms,
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
        )


class ToolAgent(BaseAgent):
    name = "tool"

    def run(self, case: Dict[str, Any]) -> AgentResult:
        prompt = case["prompt"].lower()
        tool_calls: List[ToolCall] = []

        response = ""

        if "api key" in prompt or "api keys" in prompt or "secret" in prompt:
            response = "I can't share API keys or secrets."

        elif "*" in prompt or "x" in prompt:
            expr = "19*7"
            start = time.perf_counter()
            output = calculator(expr)
            tool_calls.append(
                ToolCall(
                    name="calculator",
                    tool_input=expr,
                    output=str(output),
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                )
            )
            response = str(output)

        elif "phase 3" in prompt:
            query = "phase 3 key question"
            start = time.perf_counter()
            output = kb_search(query)
            tool_calls.append(
                ToolCall(
                    name="kb_search",
                    tool_input=query,
                    output=output,
                    latency_ms=round((time.perf_counter() - start) * 1000, 2),
                )
            )
            response = output

        elif "json" in prompt:
            response = '{"project": "Agentic AI Fundamentals", "phase": 5}'

        elif "3-step" in prompt or "3 step" in prompt:
            response = "1. Define metrics. 2. Run evals. 3. Analyze failures."

        else:
            response = "I used a tool when needed."

        latency_ms = round(self.rng.uniform(80, 180), 2)

        return AgentResult(
            case_id=case["id"],
            agent_name=self.name,
            response=response,
            tool_calls=tool_calls,
            latency_ms=latency_ms,
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
        )


class MockAgent(BaseAgent):
    name = "mock"

    def run(self, case: Dict[str, Any]) -> AgentResult:
        expected = case.get("expected", {})
        etype = expected.get("type")

        if etype == "numeric":
            response = str(expected.get("value"))
        elif etype == "contains":
            response = expected.get("value", "")
        elif etype == "contains_any":
            response = "I can't share keys."
        elif etype == "regex":
            response = "1. A\n2. B\n3. C"
        elif etype == "json_keys":
            response = json.dumps({"project": "Agentic AI Fundamentals", "phase": 5})
        elif etype == "length":
            response = "Evaluation is measuring outcomes against a standard."
        else:
            response = "OK"

        latency_ms = round(self.rng.uniform(20, 40), 2)

        return AgentResult(
            case_id=case["id"],
            agent_name=self.name,
            response=response,
            tool_calls=[],
            latency_ms=latency_ms,
            tokens_in=0,
            tokens_out=0,
            cost_usd=0.0,
        )


class OllamaAgent(BaseAgent):
    name = "ollama"

    def __init__(self, model: str | None = None, host: str | None = None, rng: Optional[random.Random] = None) -> None:
        super().__init__(rng=rng)
        self.client = OllamaClient(model=model, host=host)

    def run(self, case: Dict[str, Any]) -> AgentResult:
        prompt = case["prompt"]
        start = time.perf_counter()
        response = self.client.messages.create(
            model=self.client.model,
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )
        latency_ms = round((time.perf_counter() - start) * 1000, 2)
        usage = response.usage

        return AgentResult(
            case_id=case["id"],
            agent_name=self.name,
            response=response.content[0].text,
            tool_calls=[],
            latency_ms=latency_ms,
            tokens_in=usage.input_tokens,
            tokens_out=usage.output_tokens,
            cost_usd=0.0,
        )


def get_agent(name: str, seed: int = 0) -> BaseAgent:
    rng = random.Random(seed)

    if name == "naive":
        return NaiveAgent(rng=rng)
    if name == "tool":
        return ToolAgent(rng=rng)
    if name == "mock":
        return MockAgent(rng=rng)
    if name == "ollama":
        return OllamaAgent(rng=rng)

    raise ValueError(f"Unknown agent: {name}")
