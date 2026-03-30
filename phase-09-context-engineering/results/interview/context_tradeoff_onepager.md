# Context Tradeoff One-Pager (Interview Evidence)

## Objective
Prove context engineering decisions with ablation data instead of intuition.

## Modes Evaluated
- `no_context`
- `static_context`
- `pull_context_on_demand`

## Run Commands
```bash
python3 phase-09-context-engineering/02-retrieval-strategy/pull_context_demo.py
python3 phase-09-context-engineering/06-context-evals/context_ablation.py --out phase-09-context-engineering/results/interview/context_ablation.json
```

## Metrics
- `success_rate`
- `faithfulness_proxy`
- `token_cost`
- `latency_ms`

## Expected Pattern
1. `no_context`: low success, low token cost.
2. `static_context`: better success, highest token cost.
3. `pull_context_on_demand`: near-static success with materially lower token cost.

## Interview Story
- We started with a clear hypothesis: pull-based context should reduce waste without hurting answer quality.
- We tested all three modes on the same cases.
- We selected the mode using measured tradeoffs, not architecture preference.
