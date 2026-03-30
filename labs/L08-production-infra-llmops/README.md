# L08: Production Infra and LLMOps Controls

## Objective

Exercise reliability, observability, and release-gating controls that determine ship vs block.

## Timebox (90 minutes)

1. 10 min: infra control framing
2. 55 min: run production demos and canary checks
3. 15 min: release memo
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L08
```

Manual command sequence:

```bash
python3 phase-08-production/01-reliability/retry_demo.py
python3 phase-08-production/02-observability/structured_logging.py
python3 phase-08-production/06-llmops/monitoring_demo.py
python3 phase-08-production/06-llmops/canary_gate.py \
  --summary phase-08-production/06-llmops/sample_summary.json \
  --min-success 0.75 \
  --max-p95 2000 \
  --max-cost 0.01 \
  --max-safety-violations 0
```

## Required Artifacts

- `labs/results/L08/release_gate_memo.md`
- `labs/results/L08/checkoff.json`

## Pass Gate

- Memo shows one block condition and one pass condition with thresholds.
- Memo includes rollback action for regression.
