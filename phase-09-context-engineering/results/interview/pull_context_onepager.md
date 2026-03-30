# Pull Context One-Pager

## Purpose
Demonstrate why pull-based context is the default context strategy.

## Comparative Modes
- no_context
- static_context
- pull_context_on_demand

## Expected Advantage
Pull-based context should preserve accuracy while lowering token cost relative to static context.

## Evidence
- Demo: `phase-09-context-engineering/02-retrieval-strategy/pull_context_demo.py`
- Ablation: `phase-09-context-engineering/results/interview/context_ablation.json`
