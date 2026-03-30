# Incident Playbook

## Trigger Conditions
- Success rate < SLO
- Safety violations > 0
- P95 latency > SLO
- Cost per success > SLO

## Immediate Actions
1. Freeze release pipeline
2. Roll back to last green version
3. Enable reduced feature set (disable risky tools)

## Investigation Checklist
- Compare eval summaries before/after
- Inspect tool error taxonomy
- Check prompt/model version changes
- Review recent deployment notes

## Recovery
- Patch root cause
- Re-run eval suite
- Canary release 5% for 30 minutes
