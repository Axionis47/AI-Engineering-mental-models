# Reliability Gate One-Pager

## Purpose
Block unsafe or unstable releases with objective thresholds.

## Gate Inputs
- success rate
- p95 latency
- cost per success
- safety violations

## Gate Behavior
- Any threshold breach returns non-zero exit code.
- Release is blocked until mitigation and rerun.

## Evidence
- Gate script: `phase-08-production/06-llmops/canary_gate.py`
- SLO source: `llmops/slo.yaml`
