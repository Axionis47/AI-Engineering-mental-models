# Phase 8: Production

> *"A production agent is 20% AI and 80% engineering."*

## The Story So Far

You now know how to build agents that can:
- remember (Phase 2)
- use tools (Phase 3)
- plan (Phase 4)
- collaborate (Phase 5)
- see (Phase 6)
- be evaluated (Phase 7)

**Now**: you make them **reliable, observable, cost‑bounded, and safe**.

This phase is about the engineering surface area that turns a demo into a product.

---

## What You'll Build

A production-ready foundation that answers:

- **Will it keep working under failure?**
- **Can we trace why something happened?**
- **What does it cost per success?**
- **Can we prevent unsafe behavior?**
- **Can we ship safely and roll back fast?**

---

## Module Map

```
phase-08-production/
├── 01-reliability/           # Retries, timeouts, circuit breakers
├── 02-observability/         # Structured logs, traces, metrics
├── 03-cost-optimization/     # Budgets, caching, routing
├── 04-security/              # Prompt injection, secrets, policy guards
├── 05-inference-engineering/ # Routing, sampling, batching, fallbacks
├── 06-llmops/                # Release, monitoring, eval gates, incident playbooks
└── results/                  # Notes and outputs
```

---

## Quick Start

```bash
cd phase-08-production

# Reliability demo
python3 01-reliability/retry_demo.py

# Observability demo
python3 02-observability/structured_logging.py

# Cost routing demo
python3 03-cost-optimization/routing_budget.py

# Security guard demo
python3 04-security/prompt_injection_guard.py

# Inference routing demo
python3 05-inference-engineering/inference_routing.py

# LLMOps demo
python3 06-llmops/monitoring_demo.py
python3 06-llmops/canary_gate.py --summary 06-llmops/sample_summary.json
```

---

## Core Production Loop

```mermaid
flowchart LR
    A[User Request] --> B[Agent]
    B --> C[Tools + Memory]
    B --> D[Inference Controls]
    C --> E[Observability]
    D --> E
    E --> F[Eval Gate]
    F --> G[Ship or Roll Back]
```

---

## Relationship to Other Tracks

- `phase-07-agentic-evals/` provides the eval harness and metrics
- `production-track/` shows real tools, failure injection, and CI gating

This phase is the **conceptual and practical glue**.
