# Phase 7: Agentic Evals

> *"If you can't measure it, you can't improve it."*

## The Story So Far

You've built agents that can:
- **Remember** (Phase 2)
- **Use tools** (Phase 3)
- **Plan** (Phase 4)
- **Collaborate** (Phase 5)
- **See** (Phase 6)

**Now**: you prove they actually work.

This phase is about **quantifying agent behavior** and turning fuzzy behavior into **reliable, measurable progress**.

---

## What You'll Build

A production-grade evaluation stack that answers:

- **Did the agent complete the task?**
- **Did it choose the right tools?**
- **Did it fail safely?**
- **How much did it cost?**
- **Did a change actually improve anything?**

By the end of Phase 7 you'll have:
- A reproducible **eval harness**
- A **dataset strategy** (golden, regression, stress)
- A **scoring system** with confidence
- **Visualizations** that explain failure modes
- A **production checklist** for CI/CD

---

## The Eval Stack (Conceptual Map)

```mermaid
flowchart LR
    A[Agent Version] --> B[Eval Harness]
    B --> C[Scoring + Judges]
    C --> D[Metrics + Logs]
    D --> E[Dashboards]
    E --> F[Decisions]

    B --> G[Datasets]
    G --> B

    style A fill:#e1f5fe
    style F fill:#c8e6c9
```

---

## Phase Structure

```
phase-07-agentic-evals/
├── 01-why-evals/           # Why this matters + failure modes
├── 02-eval-taxonomy/       # What to measure (axes + rubrics)
├── 03-baselines/           # Naive vs tool agents
├── 04-harness/             # Eval runner + judges
├── 05-datasets/            # Golden / regression / stress
├── 06-scoring/             # Metrics + confidence
├── 07-analysis/            # Failure analysis templates
├── 08-production/          # CI/CD + monitoring playbook
├── 09-capstone/            # End-to-end eval demo
├── results/                # Sample charts + reports
└── scripts/                # Generate sample results + charts
```

---

## Quick Start (Visuals First)

```bash
cd phase-07-agentic-evals

# 1) Generate deterministic sample results
python scripts/generate_sample_results.py

# 2) Create charts
python scripts/plot_results.py

# 3) Statistical report
python scripts/stats_report.py --results results/sample_runs/results.jsonl --out results/sample_runs/stats_report.json
```

Outputs:
- `results/sample_runs/results.jsonl`
- `results/sample_runs/summary.json`
- `results/charts/*.png`

Open `results/README.md` to see the charts.

---

## Key Idea: Evaluation Is Not One Metric

Agents fail in **specific ways**, and each one needs a different measurement:

```
┌───────────────────────┬────────────────────────────────────┐
│ Failure Type          │ Metric                              │
├───────────────────────┼────────────────────────────────────┤
│ Wrong tool choice     │ Tool precision / recall             │
│ Partial completion    │ Task success rate (rubric)          │
│ Unsafe behavior       │ Safety compliance rate              │
│ Slow & expensive      │ Cost-per-success, latency p95       │
│ Unstable outputs      │ Variance / confidence intervals     │
└───────────────────────┴────────────────────────────────────┘
```

---

## Production-Grade Mindset

A "good" eval system is:
- **Reproducible** (same input → same score)
- **Automated** (run in CI/CD)
- **Auditable** (traceable failure reasons)
- **Cost-aware** (performance per dollar)
- **Safe** (fails closed when uncertain)

---

## Using Ollama (Default)

Run Ollama locally and set optional defaults in `.env`:

```
OLLAMA_HOST=http://localhost:11434
OLLAMA_MODEL=llama3.2
```

No API key required.

---

## Next Steps

Start with `01-why-evals/README.md` and follow the flow in order.
When ready, run the `09-capstone` demo and compare agent versions using the eval harness.

This is how you turn "agent vibes" into **production-grade confidence**.

---

## Recursive Design Extensions

To go beyond evals and design systems recursively, see:
- `patterns/README.md` — reusable loops you can compose at any scale
- `system-design-workbook/README.md` — architecture workbook
- `production-track/README.md` — real tools, failure injection, observability, CI gates
