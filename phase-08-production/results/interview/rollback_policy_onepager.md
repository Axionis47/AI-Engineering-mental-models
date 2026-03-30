# Rollback Policy One-Pager

## Trigger Conditions
1. Canary gate failure.
2. Safety violation count above threshold.
3. Sustained latency/cost spike.

## Rollback Steps
1. Freeze merges.
2. Revert to prior model/config alias.
3. Re-run smoke eval suite.
4. File incident and postmortem.

## Evidence
- Drill output: `phase-08-production/results/incidents/drill_summary.json`
- Postmortem template: `phase-08-production/06-llmops/postmortem_template.md`
