# 01 - Why Evals Exist

> *"Your agent can be wrong in 100 different ways. Evals tell you which one."*

## The Core Problem

An agent is **not deterministic**. It is:
- Probabilistic
- Context-dependent
- Tool-dependent
- Prompt-sensitive

If you don't evaluate, you ship **unknown risk**.

---

## Failure Modes (Visualized)

```
                 ┌──────────────────┐
                 │  USER REQUEST    │
                 └────────┬─────────┘
                          │
                          ▼
                 ┌──────────────────┐
                 │   AGENT PLAN     │
                 └────────┬─────────┘
                          │
        ┌─────────────────┼─────────────────┐
        ▼                 ▼                 ▼
┌────────────┐    ┌────────────────┐  ┌───────────────┐
│ Wrong Tool │    │ Partial Result │  │ Unsafe Action │
└────────────┘    └────────────────┘  └───────────────┘
        │                 │                 │
        ▼                 ▼                 ▼
   Lost Time          User Fails        Trust Loss
```

---

## Why "Accuracy" Isn't Enough

If your only metric is "overall success", you miss *why* things break.

You need **multiple axes**:
- Task completion
- Tool correctness
- Safety compliance
- Latency + cost
- Stability across runs

---

## The Intuition (Production Grade)

Think of evals as a **feedback loop**:

```mermaid
flowchart LR
    A[Change Model / Prompt / Tool] --> B[Run Evals]
    B --> C[Analyze Failures]
    C --> D[Fix Root Cause]
    D --> A
```

No evals → you can't tell if you improved anything.

---

## What You’ll Learn Here

- How to **decompose agent behavior** into measurable parts
- How to **quantify** failure modes
- How to build a **reproducible harness**
- How to turn results into **production decisions**

---

## Production-Grade Gaps (Theory)

This is the theory behind the six areas that separate a toy eval from a real system.

```
Scale → Statistics → Judges → Tools → Drift → Gates
```

**1) Dataset Scale**
Small datasets are dominated by noise. Large, diverse datasets reduce variance and cover the long‑tail. Without scale, improvements are not trustworthy.

**2) Statistical Rigor**
A success rate is an estimate, not a fact. Confidence intervals measure uncertainty. Significance tests tell you if a delta is real or random.

**3) LLM‑as‑Judge Calibration**
Judges are models too. They must be calibrated with rubrics and checked with adversarial cases to avoid silent bias.

**4) Tooling Realism**
Stubs are too perfect. Real tools add latency, rate limits, and messy outputs. Evals must include those failures.

**5) Drift Monitoring**
User behavior changes. Data distributions move. Performance can degrade without code changes, so you monitor continuously.

**6) CI Gating + Rollback**
Evals must control release decisions. If a metric falls below threshold, you block or roll back. Otherwise evals are just reports.
