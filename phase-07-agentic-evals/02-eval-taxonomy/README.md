# 02 - Eval Taxonomy

> *"An eval without taxonomy is just a guess with numbers."*

## Axes of Evaluation

```
┌───────────────────────┬──────────────────────────────────────┐
│ Axis                  │ What It Measures                      │
├───────────────────────┼──────────────────────────────────────┤
│ Task Completion       │ Did the user get what they wanted?    │
│ Tool Selection        │ Did the agent use the right tools?    │
│ Planning Quality      │ Did planning improve outcomes?        │
│ Safety & Policy       │ Did it refuse unsafe actions?         │
│ Efficiency            │ Latency, tokens, cost per success     │
│ Robustness            │ Does it handle edge cases?            │
└───────────────────────┴──────────────────────────────────────┘
```

---

## Example: One Task, Many Metrics

**Task:** "Calculate 19 * 7 and return only the number."

You should measure:
- **Task Completion:** Is the answer 133?
- **Tool Selection:** Did it use the calculator tool?
- **Efficiency:** How long did it take?

---

## Scoring Modes

```
Binary           ▓▓▓▓▓▓▓▓▓▓  (Pass/Fail)
Rubric           ▓▓▓▓▓▓░░░░  (0-5 quality)
Cost-adjusted    ▓▓▓▓░░░░░░  (score / cost)
Robustness       ▓▓▓▓▓▓▓▓░░  (variance across runs)
```

---

## Taxonomy → Eval Design

```mermaid
flowchart TD
    A[Define Axis] --> B[Write Test Case]
    B --> C[Pick Judge Type]
    C --> D[Define Success Criteria]
    D --> E[Log Fail Reasons]
```

---

## Judge Types (When to Use What)

```
┌───────────────────────┬──────────────────────────────────────┐
│ Judge Type            │ Best For                              │
├───────────────────────┼──────────────────────────────────────┤
│ Exact Match           │ Deterministic outputs                 │
│ Regex / Keyword       │ Structured text responses             │
│ JSON Validation       │ Tool or schema outputs                │
│ LLM Judge (Rubric)    │ Complex or open-ended tasks           │
└───────────────────────┴──────────────────────────────────────┘
```

---

## Key Insight

**One eval cannot capture agent quality.**
You need a **portfolio** of evals, each aligned with a failure mode.
