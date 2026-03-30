# Capstone System Story (Interview Evidence)

## Problem
Demonstrate a compact production-style agent stack that can answer domain questions, use tools, and be evaluated with release gates.

## Architecture
- Agent loop: plan-lite tool usage + memory + context assembly.
- Tools: `search_docs`, `read_doc`, `calculator`, `get_date`.
- Retrieval: local embedding index over capstone docs.
- Evals: Phase 7 harness with reproducible run metadata.
- LLMOps: canary gate with SLO thresholds.

## First-Principles Decisions
1. Add tools only where grounding is required.
2. Keep memory explicit and bounded.
3. Evaluate before claiming improvement.
4. Treat reliability and safety as release constraints.

## Failure Drill Hook
`CAPSTONE_FAILURE_MODE` enables controlled degradation scenarios:
- `tool_timeout`
- `retrieval_corruption`
- `prompt_injection`
- `context_overflow`
- `model_regression`

## Repro Commands
```bash
python3 capstone/rag/ingest.py
python3 capstone/evals/run_evals.py --cases capstone/evals/cases.jsonl --out-dir capstone/evals/results --run-id interview_run_01 --model qwen2.5:14b --seed 42
python3 phase-07-agentic-evals/scripts/stats_report.py --results capstone/evals/results/results.jsonl --out capstone/evals/results/stats_report.json
```

## What to Say in Interview
- "I used a fixed eval suite and added run metadata for auditability."
- "I added failure injection to produce synthetic incidents and validate rollback logic."
- "I chose pull-based context because it preserved quality at much lower token cost."
