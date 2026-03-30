# L10: Interview Defense and Capstone Evidence

## Objective

Assemble final interview packet from capstone execution, architecture defense, and decision-framework arguments.

## Timebox (90 minutes)

1. 10 min: interview framing
2. 55 min: capstone and gate execution (or blocked-path capture)
3. 15 min: interview packet write-up
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L10
```

Manual command sequence:

```bash
python3 -m capstone.app.demo
python3 capstone/evals/run_evals.py --out-dir labs/results/L10/capstone_eval
python3 interview-prep/run_readiness_gates.py --gates capstone --out labs/results/L10/capstone_readiness.json
```

## Required Artifacts

- `labs/results/L10/interview_packet.md`
- `labs/results/L10/checkoff.json`

## Pass Gate

- Explicit answers for:
  - Why not multi-agent?
  - Why not fine-tune?
- Uses measured evidence (evals, gates, or blocked-capstone diagnostics).
