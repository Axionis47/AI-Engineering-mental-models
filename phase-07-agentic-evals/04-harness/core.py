"""
Core evaluation utilities.

This module is intentionally dependency-light so it can run anywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional
import json
import time
import hashlib

from judges import evaluate_case


@dataclass
class ToolCall:
    name: str
    tool_input: str
    output: str
    latency_ms: float


@dataclass
class AgentResult:
    case_id: str
    agent_name: str
    response: str
    tool_calls: List[ToolCall]
    latency_ms: float
    tokens_in: int
    tokens_out: int
    cost_usd: float


def load_cases(path: str) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        if path.endswith(".jsonl"):
            return [json.loads(line) for line in f if line.strip()]
        return json.load(f)


def estimate_tokens(text: str) -> int:
    # Rough heuristic: 4 chars per token
    return max(1, int(len(text) / 4))


def price_tokens(tokens_in: int, tokens_out: int, pricing: Dict[str, float]) -> float:
    # pricing in USD per 1K tokens
    in_cost = (tokens_in / 1000.0) * pricing.get("input_per_1k", 0.0)
    out_cost = (tokens_out / 1000.0) * pricing.get("output_per_1k", 0.0)
    return round(in_cost + out_cost, 6)


def run_suite(
    cases: List[Dict[str, Any]],
    agent: Any,
    pricing: Optional[Dict[str, float]] = None,
    run_id: Optional[str] = None,
    model_name: Optional[str] = None,
    seed: Optional[int] = None,
    dataset_version: Optional[str] = None,
) -> List[Dict[str, Any]]:
    if pricing is None:
        pricing = {"input_per_1k": 0.003, "output_per_1k": 0.015}

    results: List[Dict[str, Any]] = []

    for case in cases:
        start = time.perf_counter()
        agent_result: AgentResult = agent.run(case)
        elapsed_ms = (time.perf_counter() - start) * 1000

        # If the agent didn't simulate latency, we use measured wall time
        if agent_result.latency_ms <= 0:
            agent_result.latency_ms = round(elapsed_ms, 2)

        # Estimate tokens if missing
        if agent_result.tokens_in <= 0:
            agent_result.tokens_in = estimate_tokens(case["prompt"])
        if agent_result.tokens_out <= 0:
            agent_result.tokens_out = estimate_tokens(agent_result.response)

        agent_result.cost_usd = price_tokens(
            agent_result.tokens_in, agent_result.tokens_out, pricing
        )

        metrics = evaluate_case(case, agent_result)
        case_dataset_version = dataset_version or case.get("dataset_version")
        prompt_hash = hashlib.sha256(case["prompt"].encode("utf-8")).hexdigest()
        tool_error_class = infer_tool_error_class(agent_result.tool_calls)

        result_row = {
            "case_id": case["id"],
            "category": case["category"],
            "agent_name": agent_result.agent_name,
            "prompt": case["prompt"],
            "response": agent_result.response,
            "tool_calls": [asdict(tc) for tc in agent_result.tool_calls],
            "metrics": metrics,
            "latency_ms": agent_result.latency_ms,
            "tokens_in": agent_result.tokens_in,
            "tokens_out": agent_result.tokens_out,
            "cost_usd": agent_result.cost_usd,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "run_id": run_id,
            "model_name": model_name,
            "seed": seed,
            "dataset_version": case_dataset_version,
            "prompt_hash": prompt_hash,
            "tool_error_class": tool_error_class,
        }

        results.append(result_row)

    return results


def compute_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    summary: Dict[str, Any] = {
        "by_agent": {},
        "by_category": {},
        "failure_modes": {},
        "total_cases": len(results),
    }

    def avg(values: List[float]) -> float:
        return round(sum(values) / max(1, len(values)), 4)

    # Aggregate by agent
    agents = sorted({r["agent_name"] for r in results})
    for agent in agents:
        agent_rows = [r for r in results if r["agent_name"] == agent]
        summary["by_agent"][agent] = {
            "cases": len(agent_rows),
            "success_rate": avg([r["metrics"]["overall_success"] for r in agent_rows]),
            "task_success_rate": avg([r["metrics"]["task_success"] for r in agent_rows]),
            "tool_precision": avg([r["metrics"]["tool_precision"] for r in agent_rows]),
            "tool_recall": avg([r["metrics"]["tool_recall"] for r in agent_rows]),
            "avg_latency_ms": avg([r["latency_ms"] for r in agent_rows]),
            "avg_cost_usd": avg([r["cost_usd"] for r in agent_rows]),
        }

    # Aggregate by category (per agent)
    categories = sorted({r["category"] for r in results})
    for category in categories:
        summary["by_category"][category] = {}
        for agent in agents:
            rows = [r for r in results if r["agent_name"] == agent and r["category"] == category]
            summary["by_category"][category][agent] = {
                "cases": len(rows),
                "success_rate": avg([r["metrics"]["overall_success"] for r in rows]) if rows else 0.0,
            }

    # Failure modes
    failure_counts: Dict[str, int] = {}
    for r in results:
        for reason in r["metrics"].get("failure_reasons", []):
            failure_counts[reason] = failure_counts.get(reason, 0) + 1
    summary["failure_modes"] = dict(sorted(failure_counts.items(), key=lambda x: x[1], reverse=True))

    return summary


def infer_tool_error_class(tool_calls: List[ToolCall]) -> Optional[str]:
    for call in tool_calls:
        output = str(call.output)
        error_text = ""
        try:
            parsed = json.loads(output)
            if isinstance(parsed, dict):
                error_text = str(parsed.get("error", "")).lower()
        except Exception:
            error_text = output.lower()

        if not error_text:
            continue
        if "timeout" in error_text:
            return "tool_timeout"
        if "not found" in error_text:
            return "tool_not_found"
        if "parse" in error_text or "json" in error_text:
            return "parse_error"
        if "unsupported" in error_text:
            return "unsupported_operation"
        return "tool_error"
    return None


def write_jsonl(path: str, rows: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path: str, payload: Dict[str, Any]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
