# L05: Multi-Agent Orchestration

## Objective

Run monolithic vs specialized vs hierarchical orchestration and defend the choice of multi-agent architecture.

## Timebox (90 minutes)

1. 10 min: orchestration framing
2. 55 min: execute orchestration demos
3. 15 min: write decision artifact
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L05
```

Manual command sequence:

```bash
python3 interview-prep/run_module.py phase-05-multi-agent/01-single-vs-multi/monolithic_agent.py
python3 interview-prep/run_module.py phase-05-multi-agent/01-single-vs-multi/specialized_agents.py
python3 interview-prep/run_module.py phase-05-multi-agent/03-orchestration/hierarchical.py
```

## Required Artifacts

- `labs/results/L05/orchestration_decision.md`
- `labs/results/L05/checkoff.json`

## Pass Gate

- Defends why multi-agent is justified over single-agent for a chosen task.
- Includes one complexity cost and mitigation plan.
