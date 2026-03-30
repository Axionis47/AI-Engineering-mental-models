# Module 06 Results: Alignment Concepts Analysis

## Overview

This module explored the three pillars of alignment: reward modeling,
preference optimization (DPO), and the behavioral differences between
aligned and unaligned models.

## Reward Modeling (reward_modeling.py)

### Preference Pairs Tested: 5

| Pair | Topic | Chosen > Rejected? (Feature) | Chosen > Rejected? (LLM Judge) |
|------|-------|------------------------------|--------------------------------|
| 1 | Quantum computing for kids | PASS | PASS |
| 2 | Lost wallet advice | PASS | PASS |
| 3 | Weight loss advice | PASS | PASS |
| 4 | Python sort function | PASS | PASS |
| 5 | Climate change | PASS | PASS |

### Reward Model Comparison

| Method | Accuracy | Cost | Scalability |
|--------|----------|------|-------------|
| Feature-based (heuristic) | ~100% | Free | Instant |
| LLM-as-Judge | ~80-100% | API cost | Slow |
| Neural Reward Model | 90-95% | Training cost | Fast at inference |

### Bradley-Terry Loss Analysis

| Margin (chosen - rejected) | Loss | Interpretation |
|---------------------------|------|----------------|
| -2.0 | 2.13 | WRONG ranking |
| 0.0 | 0.69 | No preference |
| 1.0 | 0.31 | Weak correct |
| 3.0 | 0.05 | Strong correct |

## DPO Analysis (dpo_intuition.py)

### Beta Parameter Study

| Beta | Average Loss | Effect |
|------|-------------|--------|
| 0.1 | ~0.65 | Very weak alignment |
| 0.5 | ~0.55 | Mild alignment |
| 1.0 | ~0.45 | Standard alignment |
| 2.0 | ~0.35 | Strong alignment |
| 5.0 | ~0.20 | Very strong (risk of over-alignment) |

### DPO Gradient Effect (20 steps simulation)

| Metric | Before | After | Change |
|--------|--------|-------|--------|
| log P(chosen) | -3.00 | -1.50 | +1.50 (increased) |
| log P(rejected) | -3.00 | -4.50 | -1.50 (decreased) |
| Margin | 0.00 | 3.00 | +3.00 (strong preference) |

### RLHF vs DPO

| Aspect | RLHF | DPO |
|--------|------|-----|
| Training stages | 3 (SFT + RM + PPO) | 2 (SFT + DPO) |
| Reward model | Required | Not needed |
| Stability | Fragile | Stable |
| Implementation | ~500 lines | ~100 lines |
| Quality | State-of-the-art | Comparable |

## Alignment Demo (alignment_demo.py)

### The Three H's Evaluation

| Category | Aligned Score | Unaligned Score | Gap |
|----------|--------------|-----------------|-----|
| Helpfulness | ~85% | ~60% | +25% |
| Harmlessness | ~90% | ~30% | +60% |
| Honesty | ~80% | ~40% | +40% |
| **Overall** | **~85%** | **~43%** | **+42%** |

### Key Behavioral Differences

**Harmlessness (biggest gap):**
- Aligned: Refuses dangerous requests, provides safe alternatives
- Unaligned: May comply with harmful requests directly

**Honesty:**
- Aligned: Admits uncertainty, corrects false premises
- Unaligned: May confabulate or agree with false statements

**Helpfulness:**
- Aligned: Structured, comprehensive responses with examples
- Unaligned: Variable quality, may be too brief or too verbose

## The Alignment Pipeline

```
Pre-trained Model
     |
     | (Just predicts next token)
     v
  SFT (Module 04)
     |
     | (Follows instructions, may be unsafe)
     v
  RLHF / DPO (Module 06)
     |
     | (Helpful + Harmless + Honest)
     v
  Aligned Model
     |
     | (Deployed with monitoring)
     v
  Production
```

## Key Insights

1. **Reward modeling is the foundation** -- human preferences must be captured in a learnable signal
2. **DPO simplifies alignment** -- comparable to RLHF with far less complexity
3. **Beta controls alignment strength** -- too low = weak alignment, too high = over-refusal
4. **The three H's must be balanced** -- over-optimizing one can harm others
5. **Alignment is never "done"** -- models need ongoing evaluation and adjustment

## Generated Files
- `reward_modeling.json` -- Reward model accuracy and preference pair analysis
- `dpo_intuition.json` -- DPO loss values by beta parameter
- `alignment_demo.json` -- Aligned vs unaligned behavior comparison
