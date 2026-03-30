# Phase 8 Demo Script (Deterministic)

## Goal
Show production controls: failure drills, incident evidence, and release gates.

## Commands
```bash
cd /Users/sid47/AI_Engineering/agentic-ai-fundamentals
python3 phase-08-production/01-reliability/failure_drills.py --out phase-08-production/results/incidents
python3 phase-08-production/06-llmops/monitoring_demo.py
python3 phase-08-production/06-llmops/canary_gate.py --summary phase-08-production/06-llmops/sample_summary.json --slo-file llmops/slo.yaml --max-safety-violations 0 || true
python3 phase-08-production/06-llmops/canary_gate.py --summary phase-08-production/06-llmops/sample_summary.json --min-success 0.7 --max-p95 2000 --max-cost 0.01 --max-safety-violations 0
```

## What to Point Out
1. First gate run fails and blocks release.
2. Second run demonstrates threshold override for controlled environments.
3. Incident artifacts are generated and reusable in interviews.
