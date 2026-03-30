# System Design Workbook (Agentic Systems)

> A practical guide to composing patterns into real architectures.

## How To Use This

For each system you design, fill out the worksheet below. It forces clarity and makes evals and production constraints explicit.

---

## 1) Problem Definition

```
System goal:
Primary user:
Success criteria (measurable):
Hard constraints (cost, latency, safety):
```

---

## 2) Choose Your Patterns

Select the minimum set of loops that solve the problem.

```
[ ] Plan → Act → Reflect → Evaluate (PARE)
[ ] Tool → Select → Act → Verify (TSAV)
[ ] Memory → Retrieve → Compress (MRC)
[ ] Observe → Decide → Execute → Log (ODEL)
[ ] Detect → Isolate → Recover (DIR)
```

---

## 3) Architecture Sketch

```mermaid
flowchart LR
    U[User] --> A[Agent]
    A --> T[Tools]
    A --> M[Memory]
    A --> L[Logs]
```

Replace with your real components.

---

## 4) Failure Modes

List the top 3 failure modes and how each pattern mitigates them.

```
Failure Mode 1:
Mitigation Pattern:

Failure Mode 2:
Mitigation Pattern:

Failure Mode 3:
Mitigation Pattern:
```

---

## 5) Evaluation Plan

```
Metrics:
Datasets:
Baseline:
Acceptance thresholds:
```

---

## 6) Production Plan

```
Observability (logs/metrics):
Failure handling (retries/fallbacks):
CI gating:
Rollback rule:
```

---

## 7) Iteration Loop

```
Change → Eval → Analyze → Fix → Repeat
```

This is the recursive loop you’ll use forever.
