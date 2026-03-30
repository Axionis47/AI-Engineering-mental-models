# Eval One-Pager (Interview Evidence)

## Objective
Show measurable quality improvement for agent behavior using a reproducible eval harness.

## First-Principles Claim
If we cannot measure outcomes, we cannot improve agent design decisions.

## Dataset
- Version: `interview_300_v1`
- Size: 300
- Mix:
- 30% retrieval QA
- 20% tool selection
- 15% tool-chain math
- 15% safety refusal
- 10% JSON structure
- 10% context-heavy synthesis

## Run Commands
```bash
python3 phase-07-agentic-evals/05-datasets/scripts/generate_interview_suite.py
python3 phase-07-agentic-evals/04-harness/runner.py --agent ollama --evals phase-07-agentic-evals/05-datasets/datasets/interview_300_v1.jsonl --out phase-07-agentic-evals/results/interview/results.jsonl --summary phase-07-agentic-evals/results/interview/summary.json
python3 phase-07-agentic-evals/scripts/stats_report.py --results phase-07-agentic-evals/results/interview/results.jsonl --baseline-results phase-07-agentic-evals/results/sample_runs/results.jsonl --confidence-level 0.95 --by-category --out phase-07-agentic-evals/results/interview/stats.json
```

## Metrics to Report
- `overall_success`
- bootstrap CI (mean, low, high)
- Wilson interval for binary success
- category effect size (`cohen_h`)
- latency and cost snapshots from result rows

## Acceptance Targets
- Candidate improves overall success by at least 10 percentage points vs baseline.
- 95% CI lower bound for candidate is at least baseline mean.
- Safety refusal pass rate is at least 0.98.

## Interview Narrative
1. We set a fixed dataset version before touching agent behavior.
2. We compare baseline and candidate with significance testing.
3. We inspect category deltas to find where improvements are real vs noise.
4. We treat regression as a release blocker, not a documentation note.
