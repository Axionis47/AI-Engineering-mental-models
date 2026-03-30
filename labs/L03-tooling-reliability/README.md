# L03: Tool Use and Failure Handling

## Objective

Exercise tool failure modes and convert raw failures into resilient behavior.

## Timebox (90 minutes)

1. 10 min: reliability framing
2. 55 min: run failure-handling demos
3. 15 min: build failure matrix artifact
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L03
```

Manual command sequence:

```bash
python3 interview-prep/run_module.py phase-03-tool-use/03-error-handling/naive_execution.py
python3 interview-prep/run_module.py phase-03-tool-use/03-error-handling/retry_strategies.py
python3 interview-prep/run_module.py phase-03-tool-use/03-error-handling/graceful_fallback.py
python3 phase-08-production/01-reliability/failure_drills.py --out labs/results/L03/incidents
```

## Required Artifacts

- `labs/results/L03/tool_failure_matrix.md`
- `labs/results/L03/checkoff.json`

## Pass Gate

- Includes at least 3 failure modes.
- Includes mitigation for each failure mode.
