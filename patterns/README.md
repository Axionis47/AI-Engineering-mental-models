# Patterns Index (Recursive Agent Design)

> Reusable loops you can apply at any level of an agentic system.

## Why This Exists

Agent systems succeed when you can **reuse the same patterns at different scales**:
- inside a single tool call
- inside a single agent
- across a multi-agent system

These loops are **recursive**: you can compose them into larger architectures.

---

## Core Loops (Names + Intuition)

```
Plan → Act → Reflect → Evaluate
Tool → Select → Act → Verify
Memory → Retrieve → Compress
Observe → Decide → Execute → Log
Detect → Isolate → Recover
```

---

## Pattern Cards

### 1) Plan → Act → Reflect → Evaluate (PARE)
**Use when:** tasks are multi-step or ambiguous
**Inputs:** goal, constraints
**Outputs:** action plan + next action
**Failure modes:** over-planning, hallucinated steps
**How to measure:** task success rate, step completion, plan quality

### 2) Tool → Select → Act → Verify (TSAV)
**Use when:** tools must be chosen correctly
**Inputs:** tool catalog, task
**Outputs:** tool call + verification result
**Failure modes:** wrong tool, missing tool, tool misuse
**How to measure:** tool precision/recall, error recovery rate

### 3) Memory → Retrieve → Compress (MRC)
**Use when:** context is large or repeated
**Inputs:** memory store + query
**Outputs:** compressed context
**Failure modes:** missing key info, stale info
**How to measure:** retrieval relevance, answer faithfulness

### 4) Observe → Decide → Execute → Log (ODEL)
**Use when:** system must be auditable
**Inputs:** telemetry + state
**Outputs:** decision + trace
**Failure modes:** missing logs, untraceable errors
**How to measure:** log completeness, decision reproducibility

### 5) Detect → Isolate → Recover (DIR)
**Use when:** external tools can fail
**Inputs:** error signals
**Outputs:** safe fallback or retry
**Failure modes:** infinite retries, silent failure
**How to measure:** recovery success rate, time-to-recover

---

## Pattern Map (Recursive Composition)

```mermaid
flowchart TD
    A[Task] --> B[PARE]
    B --> C[TSAV]
    B --> D[MRC]
    C --> E[ODEL]
    D --> E
    E --> F[DIR]
    F --> B

    style B fill:#e1f5fe
    style E fill:#c8e6c9
```

---

## How To Use This Index

1. Identify the failure mode.
2. Choose the matching pattern.
3. Apply it at the smallest possible scope.
4. Repeat at higher levels if needed.

This is how you build **recursive, production-grade agent systems**.
