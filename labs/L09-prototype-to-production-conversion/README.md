# L09: Prototype-to-Production Workflow Conversion

## Objective

Convert a prototype multi-agent workflow into an end-to-end gated workflow specification.

## Timebox (90 minutes)

1. 10 min: conversion framing
2. 55 min: run conversion-support tooling
3. 15 min: write conversion spec
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L09
```

Manual command sequence:

```bash
python3 production-track/demo.py
python3 interview-prep/run_readiness_gates.py --gates sanity eval production --out labs/results/L09/readiness_report.json
python3 phase-14-decision-frameworks/01-approach-selection/approach_selector.py
```

## Required Artifacts

- `labs/results/L09/workflow_conversion_spec.md`
- `labs/results/L09/checkoff.json`

## Pass Gate

- Spec contains data flow, error flow, and release gate wiring.
- Spec includes migration path from prototype to production runtime.
