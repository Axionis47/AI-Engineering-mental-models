# Lessons Learned from Failure Post-Mortems

## Root Cause Distribution

| Category | Count | Percentage |
|----------|-------|-----------|
| Over-engineering | 1 | 20% |
| Under-engineering | 1 | 20% |
| Missing evals | 1 | 20% |
| Missing guardrails | 1 | 20% |
| Wrong approach | 1 | 20% |

## Complexity Mismatch Analysis

| Case | Rung Used | Rung Needed | Over/Under |
|------|-----------|-------------|------------|
| FAQ Bot | 6 | 2 | Over by 4 |
| Medical Bot | 1 | 3 | Under by 2 |
| Context Overflow | 1 | 3 | Under by 2 |
| Agent Loop | 4 | 4 | Correct rung, missing guards |
| Fine-Tune Fiasco | 5 | 2 | Over by 3 |

## Reusable Lessons

1. **Every loop needs a limit.** No exceptions. (Case 4)
2. **Test with production-scale data.** Demos lie. (Case 3)
3. **High-stakes domains need safety layers.** No shortcuts. (Case 2)
4. **Don't build a factory for a lemonade stand.** (Case 1)
5. **Fine-tuning is a scalpel, not a sledgehammer.** (Case 5)

## The Meta-Pattern

3 out of 5 failures were caused by using the wrong complexity rung. The fix was always: go simpler. Use the Complexity Ladder systematically.
