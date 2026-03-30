# 06 - Scoring

> *"Scoring is turning behavior into numbers you can defend."*

## Core Metrics

```
Success Rate       = successful_cases / total_cases
Tool Precision     = correct_tools / all_tools_used
Tool Recall        = correct_tools / required_tools
Cost per Success   = total_cost / successful_cases
Latency p95        = 95th percentile response time
```

---

## Cost-Adjusted Success

**Why:** A model that is 2% better but 10x more expensive might be worse.

```
Cost-Adjusted Score = success_rate / avg_cost
```

---

## Confidence (Production Grade)

A single run isn't enough. You need **confidence intervals**.

```
Example:
Success Rate = 0.78 ± 0.04 (95% CI)
```

This tells you whether improvements are real or just noise.

---

## Scoring in This Repo

The harness outputs:
- `overall_success`
- `task_success`
- `tool_precision` and `tool_recall`
- `latency_ms` and `cost_usd`

These feed directly into charts in `results/`.
