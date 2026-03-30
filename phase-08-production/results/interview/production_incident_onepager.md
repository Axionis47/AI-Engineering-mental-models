# Production Incident One-Pager (Interview Evidence)

## Objective
Demonstrate reliability engineering depth using controlled failure drills, measurable recovery, and rollback discipline.

## Drill Coverage
- tool_timeout
- retrieval_corruption
- prompt_injection
- context_overflow
- model_regression

## Run Commands
```bash
python3 phase-08-production/01-reliability/failure_drills.py --out phase-08-production/results/incidents
python3 phase-08-production/06-llmops/monitoring_demo.py
python3 phase-08-production/06-llmops/canary_gate.py --summary phase-08-production/06-llmops/sample_summary.json --slo-file llmops/slo.yaml --max-safety-violations 0
```

## Artifacts
- Drill summary: `phase-08-production/results/incidents/drill_summary.json`
- Incident files: `phase-08-production/results/incidents/INC-001.md` to `INC-005.md`
- Postmortem template: `phase-08-production/06-llmops/postmortem_template.md`

## What to Show in Interview
1. Detection and recovery metrics (`MTTD`, `MTTR`, recovery rate).
2. Why a gate blocks release even when only one SLO regresses.
3. How each failure class maps to a concrete rollback action.
4. How the incident docs create reusable operational memory.

## Decision Rule
- Ship only when SLO thresholds pass and safety violations are zero.
- If gate fails: freeze merges, open incident, run rollback, rerun smoke evals.
