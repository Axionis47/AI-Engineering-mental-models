# Phase 9 Demo Script (Deterministic)

## Goal
Show why pull-based context is chosen using ablation evidence.

## Commands
```bash
cd /Users/sid47/AI_Engineering/agentic-ai-fundamentals
python3 phase-09-context-engineering/02-retrieval-strategy/pull_context_demo.py
python3 phase-09-context-engineering/06-context-evals/context_ablation.py --out phase-09-context-engineering/results/interview/context_ablation.json
```

## What to Point Out
1. `no_context` has low quality but low token cost.
2. `static_context` increases cost sharply.
3. `pull_context_on_demand` retains quality with lower cost.
