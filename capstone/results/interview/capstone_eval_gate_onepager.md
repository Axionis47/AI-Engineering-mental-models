# Capstone Eval Gate One-Pager

## Purpose
Apply the same evaluation discipline from Phase 7 to the capstone system.

## Flow
1. Run capstone evals with fixed seed and run ID.
2. Generate summary and statistical report.
3. Use gate outcomes to decide release readiness.

## Evidence
- Eval runner: `capstone/evals/run_evals.py`
- Results: `capstone/evals/results/results.jsonl`
- Stats: `capstone/evals/results/stats_report.json`
