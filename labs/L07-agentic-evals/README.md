# L07: Agentic Evaluation Lab

## Objective

Run evaluation harness workflows and produce baseline-vs-candidate evidence with confidence interpretation.

## Timebox (90 minutes)

1. 10 min: eval design framing
2. 55 min: harness and stats execution
3. 15 min: interpretation write-up
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L07
```

Manual command sequence:

```bash
python3 phase-07-agentic-evals/scripts/generate_sample_results.py
python3 phase-07-agentic-evals/04-harness/runner.py \
  --agent mock \
  --evals phase-07-agentic-evals/04-harness/evals.json \
  --out labs/results/L07/eval_runner_results.jsonl \
  --summary labs/results/L07/eval_runner_summary.json
python3 phase-07-agentic-evals/scripts/stats_report.py \
  --results phase-07-agentic-evals/results/sample_runs/results.jsonl \
  --out labs/results/L07/eval_report.json
```

## Required Artifacts

- `labs/results/L07/eval_report.json`
- `labs/results/L07/eval_interpretation.md`
- `labs/results/L07/checkoff.json`

## Pass Gate

- Includes baseline/candidate interpretation.
- Explains confidence interval implications for release decisions.
