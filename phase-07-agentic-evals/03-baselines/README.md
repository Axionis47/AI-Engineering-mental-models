# 03 - Baselines

> *"Improvement only means something compared to a baseline."*

## Why Baselines Matter

If your new agent scores 75%, is that good?
You only know by comparing it to:
- A **naive baseline** (no tools, no planning)
- A **tool baseline** (simple tool usage)

---

## Baseline 1: Naive Agent

**Behavior:**
- Answers directly
- No tools
- Often wrong on numeric or lookup tasks

Run:

```bash
python naive_agent.py
```

---

## Baseline 2: Tool Agent

**Behavior:**
- Uses a calculator for math
- Uses a tiny KB for lookup

Run:

```bash
python tool_agent.py
```

---

## How Baselines Feed Evals

The eval harness compares these baselines and produces:
- Success rate deltas
- Tool precision/recall
- Cost and latency tradeoffs

You’ll see these differences visualized in `results/`.
