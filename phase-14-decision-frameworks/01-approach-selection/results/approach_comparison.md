# Approach Comparison Results

## Summary

Three approaches tested against 5 diverse scenarios:

| Approach | Best For | Scenarios Where It Wins |
|----------|----------|------------------------|
| **Prompt Engineering** | Simple, well-defined tasks | 2/5 (40%) |
| **RAG** | Custom or dynamic knowledge | 2/5 (40%) |
| **Fine-Tuning** | Custom behavior with data | 1/5 (20%) |

## Key Finding

Prompt engineering solves more problems than most engineers expect. The instinct to reach for RAG or fine-tuning is often premature.

## The Complexity Ladder Distribution

```
Rung 1 (Direct Prompt):     ~40% of problems
Rung 2 (Few-Shot):          ~25% of problems
Rung 3 (RAG):               ~20% of problems
Rung 4 (Agent):             ~10% of problems
Rung 5 (Fine-Tuning):        ~4% of problems
Rung 6 (Multi-Agent):        ~1% of problems
```

## Decision Rule

Always try the simpler approach first. Upgrade only when you can demonstrate the simpler approach fails on a specific eval case.
