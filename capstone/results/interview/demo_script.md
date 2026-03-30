# Capstone Demo Script (Deterministic)

## Goal
Show end-to-end system operation with reproducible eval output.

## Commands
```bash
cd /Users/sid47/AI_Engineering/agentic-ai-fundamentals
python3 capstone/rag/ingest.py
python3 capstone/evals/run_evals.py --cases capstone/evals/cases.jsonl --out-dir capstone/evals/results --run-id interview_run_01 --model qwen2.5:14b --seed 42
python3 phase-07-agentic-evals/scripts/stats_report.py --results capstone/evals/results/results.jsonl --out capstone/evals/results/stats_report.json
```

## Optional Failure Drill Demo
```bash
export CAPSTONE_FAILURE_MODE=model_regression
export CAPSTONE_FAILURE_RATE=1.0
python3 capstone/evals/run_evals.py --cases capstone/evals/cases.jsonl --out-dir capstone/evals/results_failure --run-id interview_failure --model qwen2.5:14b --seed 42
unset CAPSTONE_FAILURE_MODE
unset CAPSTONE_FAILURE_RATE
```

## What to Point Out
1. Reproducibility comes from fixed cases + run metadata.
2. Failure mode injection gives safe battle-scar practice.
3. Same harness and statistics pipeline are reused.
