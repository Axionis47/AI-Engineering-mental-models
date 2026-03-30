# Phase 7 Demo Script (Deterministic)

## Goal
Show measurement rigor: dataset versioning, run metadata, and statistical comparison.

## Commands
```bash
cd /Users/sid47/AI_Engineering/agentic-ai-fundamentals
python3 phase-07-agentic-evals/05-datasets/scripts/generate_interview_suite.py
python3 phase-07-agentic-evals/04-harness/runner.py --agent mock --evals phase-07-agentic-evals/05-datasets/datasets/interview_300_v1.jsonl --out phase-07-agentic-evals/results/interview/results_mock.jsonl --summary phase-07-agentic-evals/results/interview/summary_mock.json --run-id demo_phase7 --dataset-version interview_300_v1 --seed 42
python3 phase-07-agentic-evals/scripts/stats_report.py --results phase-07-agentic-evals/results/interview/results_mock.jsonl --baseline-results phase-07-agentic-evals/results/sample_runs/results.jsonl --confidence-level 0.95 --by-category --out phase-07-agentic-evals/results/interview/stats_mock.json
```

## What to Point Out
1. `results_mock.jsonl` has metadata columns (`run_id`, `model_name`, `seed`, `dataset_version`, `prompt_hash`).
2. `stats_mock.json` includes bootstrap CI, Wilson interval, z-test, and effect size.
3. Category deltas show where improvement should be targeted next.
