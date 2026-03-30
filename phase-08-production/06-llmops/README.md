# 06 - LLMOps (Production Lifecycle)

> *"LLMOps is the system that keeps your agent reliable over time."*

## First Principles

1. **Models drift** even when code does not.
2. **Quality is a distribution**, not a single number.
3. **Latency and cost are product features.**
4. **Every release must be reversible.**

---

## The LLMOps Loop

```mermaid
flowchart LR
    A[Ship Change] --> B[Canary / Shadow]
    B --> C[Observe Metrics]
    C --> D[Evaluate + Analyze]
    D --> E[Decide: Roll Forward or Roll Back]
    E --> A
```

---

## What LLMOps Covers

- **Release Management**: versioning prompts, tools, and models
- **Observability**: logs, traces, metrics, error taxonomy
- **Evaluation**: offline suites + online monitoring
- **Cost Control**: budgets, routing, caching
- **Safety**: guardrails, redaction, policy checks
- **Incident Response**: rollback, kill‑switch, post‑mortems

---

## Run the Demo

```bash
python3 06-llmops/monitoring_demo.py
python3 06-llmops/canary_gate.py --summary 06-llmops/sample_summary.json --slo-file llmops/slo.yaml --max-safety-violations 0
```

You can also override thresholds directly:

```bash
python3 06-llmops/canary_gate.py \
  --summary 06-llmops/sample_summary.json \
  --min-success 0.8 \
  --max-p95 1500 \
  --max-cost 0.01 \
  --max-safety-violations 0
```

---

## Minimum Production Artifacts

```
- Prompt registry (versioned)
- Model registry (versioned)
- Eval suite + baseline
- Canary gate thresholds
- Incident playbook
```

See `llmops/` at the repo root for templates.

---

## Example Metrics

```
Success Rate (SLO)     >= 0.85
P95 Latency            <= 1200ms
Cost per Success       <= $0.01
Safety Violations      == 0
```

---

## Why This Matters

A good agent today can drift tomorrow.
LLMOps is how you keep it **reliable, safe, and profitable**.
