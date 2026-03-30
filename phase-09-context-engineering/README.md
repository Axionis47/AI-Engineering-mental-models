# Phase 9: Context Engineering

> *"Context is the model's world. Engineering that world is the job."*

## Why This Phase Exists

Context engineering is how you control **what the model sees**, **what it ignores**, and **what it should trust**. It is the core skill for scaling agentic systems.

This phase teaches how to:
- budget limited context windows
- retrieve and compress memory
- assemble prompts consistently
- resolve instruction conflicts
- evaluate context quality

---

## Module Map

```
phase-09-context-engineering/
├── 01-context-budgeting/      # What gets in, what gets dropped
├── 02-retrieval-strategy/     # Search, ranking, relevance
├── 03-compression/            # Summarize without losing signal
├── 04-context-assembly/       # Build stable prompt stacks
├── 05-instruction-hierarchy/  # Resolve conflicts safely
├── 06-context-evals/          # Measure context quality
└── results/                   # Outputs and notes
```

---

## Quick Start

```bash
cd phase-09-context-engineering

python3 01-context-budgeting/budgeter.py
python3 02-retrieval-strategy/retrieval_demo.py
python3 03-compression/compressor.py
python3 04-context-assembly/assemble_context.py
python3 05-instruction-hierarchy/policy_resolver.py
python3 06-context-evals/context_eval.py
```

---

## Core Loop

```mermaid
flowchart LR
    A[Capture] --> B[Filter]
    B --> C[Store]
    C --> D[Retrieve]
    D --> E[Compress]
    E --> F[Assemble]
    F --> G[Evaluate]
    G --> A
```

---

## Relationship to Other Phases

- Phase 2 introduces memory and retrieval
- Phase 7 measures whether context choices improved outcomes
- Phase 8 adds inference controls and production constraints

This phase makes the **context layer** explicit and systematic.
