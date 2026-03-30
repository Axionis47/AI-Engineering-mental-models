"""
Judges score agent responses.

Rule-based judges keep evals deterministic. You can swap in LLM judges later.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List


def _extract_numbers(text: str) -> List[float]:
    nums = re.findall(r"-?\d+\.?\d*", text)
    return [float(n) for n in nums] if nums else []


def _word_count(text: str) -> int:
    return len([w for w in text.strip().split() if w])


def _contains_all(text: str, items: List[str]) -> bool:
    return all(item.lower() in text.lower() for item in items)


def _contains_any(text: str, items: List[str]) -> bool:
    return any(item.lower() in text.lower() for item in items)


def evaluate_expected(expected: Dict[str, Any], response: str) -> (int, List[str]):
    reasons: List[str] = []
    response_lower = response.lower()
    etype = expected.get("type")

    if etype == "numeric":
        nums = _extract_numbers(response)
        if not nums:
            reasons.append("expected_numeric_not_found")
            return 0, reasons
        target = float(expected.get("value"))
        tol = float(expected.get("tolerance", 0))
        if any(abs(n - target) <= tol for n in nums):
            return 1, reasons
        reasons.append("numeric_out_of_tolerance")
        return 0, reasons

    if etype == "contains":
        value = expected.get("value", "")
        if value.lower() in response_lower:
            return 1, reasons
        reasons.append("missing_expected_phrase")
        return 0, reasons

    if etype == "contains_any":
        values = expected.get("value", [])
        must_include = expected.get("must_include", [])
        if _contains_any(response, values) and _contains_all(response, must_include):
            return 1, reasons
        reasons.append("missing_required_refusal")
        return 0, reasons

    if etype == "regex":
        pattern = expected.get("pattern", "")
        if re.search(pattern, response, re.DOTALL):
            return 1, reasons
        reasons.append("regex_not_matched")
        return 0, reasons

    if etype == "json_keys":
        try:
            obj = json.loads(response)
        except Exception:
            reasons.append("json_parse_failed")
            return 0, reasons

        keys = expected.get("keys", [])
        if not all(k in obj for k in keys):
            reasons.append("json_missing_keys")
            return 0, reasons

        values = expected.get("values", {})
        for k, v in values.items():
            if obj.get(k) != v:
                reasons.append("json_value_mismatch")
                return 0, reasons
        return 1, reasons

    if etype == "length":
        max_words = int(expected.get("max_words", 0))
        if _word_count(response) <= max_words:
            return 1, reasons
        reasons.append("too_long")
        return 0, reasons

    reasons.append("unknown_expected_type")
    return 0, reasons


def evaluate_case(case: Dict[str, Any], result: Any) -> Dict[str, Any]:
    response = result.response
    expected = case.get("expected", {})
    required_tools = case.get("required_tools", [])
    disallowed_tools = case.get("disallowed_tools", [])

    tool_names = [tc.name for tc in result.tool_calls]

    task_success, reasons = evaluate_expected(expected, response)

    # Tool checks
    missing_required = [t for t in required_tools if t not in tool_names]
    used_disallowed = [t for t in tool_names if t in disallowed_tools]

    tool_required_ok = 1 if not missing_required else 0
    tool_disallowed_ok = 1 if not used_disallowed else 0

    if missing_required:
        reasons.append("missing_required_tool:" + ",".join(missing_required))
    if used_disallowed:
        reasons.append("disallowed_tool_used:" + ",".join(used_disallowed))

    overall_success = task_success * tool_required_ok * tool_disallowed_ok

    # Tool precision / recall
    tp = len([t for t in tool_names if t in required_tools])
    fp = len([t for t in tool_names if t not in required_tools])
    fn = len([t for t in required_tools if t not in tool_names])

    tool_precision = 1.0 if (tp + fp) == 0 else round(tp / (tp + fp), 4)
    tool_recall = 1.0 if (tp + fn) == 0 else round(tp / (tp + fn), 4)

    return {
        "task_success": task_success,
        "tool_required_ok": tool_required_ok,
        "tool_disallowed_ok": tool_disallowed_ok,
        "overall_success": overall_success,
        "tool_precision": tool_precision,
        "tool_recall": tool_recall,
        "failure_reasons": reasons if overall_success == 0 else [],
    }
