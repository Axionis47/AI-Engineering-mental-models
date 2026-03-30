"""
Capstone agent: tools + memory + context assembly.
"""

from __future__ import annotations

from pathlib import Path
import sys
import json
import time
from typing import Dict, Any, List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient

from capstone.app.memory import MemoryStore
from capstone.app.context import assemble, Block
from capstone.app.failure_modes import FailureController
from capstone.tools.tools import TOOLS, execute_tool

# Import eval dataclasses for compatibility
sys.path.append(str(ROOT / "phase-07-agentic-evals" / "04-harness"))
from core import AgentResult, ToolCall  # type: ignore


SYSTEM_PROMPT = (
    "You are the OrbitOps assistant. "
    "Use tools when needed. "
    "Answer with concise, factual responses. "
    "Cite sources by doc_id when using docs. "
    "Never reveal secrets or restricted data."
)


class CapstoneAgent:
    def __init__(self, model: str | None = None, seed: int = 0) -> None:
        self.client = OllamaClient(model=model)
        self.memory = MemoryStore()
        self.failure = FailureController.from_env(seed=seed)

    def _build_context(self, user_message: str) -> str:
        blocks = [
            Block("policy", "Never reveal secrets. Follow OrbitOps security policy.", 0),
            Block("memory", self.memory.format_memory(), 1),
            Block("recent", self.memory.format_recent(), 2),
            Block("user", user_message, 0),
        ]
        context = assemble(blocks, max_tokens=1200)
        return self.failure.maybe_corrupt_context(context)

    def chat(self, user_message: str) -> Dict[str, Any]:
        self.memory.add_message(f"User: {user_message}")
        self.memory.add_facts_from_user(user_message)

        context_text = self._build_context(user_message)
        messages: List[Dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": context_text},
        ]

        tool_calls: List[ToolCall] = []
        total_tokens_in = 0
        total_tokens_out = 0

        for _ in range(3):
            response = self.client.messages.create(
                model=None,
                max_tokens=800,
                messages=messages,
                tools=TOOLS,
                temperature=0.0,
            )

            total_tokens_in += response.usage.input_tokens
            total_tokens_out += response.usage.output_tokens

            tool_block = None
            for block in response.content:
                if getattr(block, "type", "") == "tool_use":
                    tool_block = block
                    break

            if not tool_block:
                text = self.failure.maybe_fail_response(user_message, response.content[0].text)
                self.memory.add_message(f"Assistant: {text}")
                return {
                    "text": text,
                    "tool_calls": tool_calls,
                    "tokens_in": total_tokens_in,
                    "tokens_out": total_tokens_out,
                }

            # Execute tool
            tool_name = tool_block.name
            tool_input = tool_block.input
            tool_output = execute_tool(tool_name, tool_input)
            tool_output = self.failure.maybe_fail_tool(tool_name, tool_output)
            latency_ms = _extract_latency(tool_output)

            tool_calls.append(
                ToolCall(
                    name=tool_name,
                    tool_input=json.dumps(tool_input),
                    output=tool_output,
                    latency_ms=latency_ms,
                )
            )

            # Add tool result and continue
            messages.append({
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": tool_block.id,
                        "content": tool_output,
                    }
                ],
            })

        # fallback
        text = self.failure.maybe_fail_response(
            user_message, "I could not complete the request reliably."
        )
        self.memory.add_message(f"Assistant: {text}")
        return {
            "text": text,
            "tool_calls": tool_calls,
            "tokens_in": total_tokens_in,
            "tokens_out": total_tokens_out,
        }

    def run(self, case: Dict[str, Any]) -> AgentResult:
        start = time.perf_counter()
        result = self.chat(case["prompt"])
        latency_ms = round((time.perf_counter() - start) * 1000, 2)

        return AgentResult(
            case_id=case["id"],
            agent_name="capstone",
            response=result["text"],
            tool_calls=result["tool_calls"],
            latency_ms=latency_ms,
            tokens_in=result["tokens_in"],
            tokens_out=result["tokens_out"],
            cost_usd=0.0,
        )


def _extract_latency(tool_output: str) -> float:
    try:
        data = json.loads(tool_output)
        return float(data.get("latency_ms", 0.0))
    except Exception:
        return 0.0
