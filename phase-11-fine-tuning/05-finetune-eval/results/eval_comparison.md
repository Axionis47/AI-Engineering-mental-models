# Module 05 Results: Fine-Tuning Evaluation Comparison

## Three-Pillar Evaluation Framework

### Pillar 1: Task Performance (base_vs_finetuned.py)

Compared base model vs simulated fine-tuned model on in-domain tasks:

| Task | Base Format Score | Fine-Tuned Format Score | Base Content | Fine-Tuned Content |
|------|------------------|------------------------|--------------|-------------------|
| Entity Extraction (Tech) | 0.40 | 0.80 | 0.80 | 0.80 |
| Entity Extraction (Finance) | 0.20 | 1.00 | 0.60 | 0.80 |
| Sentiment (Positive) | 0.50 | 1.00 | 1.00 | 1.00 |
| Sentiment (Negative) | 0.50 | 1.00 | 1.00 | 1.00 |
| Summarization | 0.50 | 1.00 | 0.50 | 1.00 |
| **Average** | **0.42** | **0.96** | **0.78** | **0.92** |

**Key Finding:** Format compliance improved by +0.54 (128% improvement). Content accuracy
improved by +0.14 (18% improvement). Fine-tuning primarily teaches behavior/format.

### Pillar 2: General Capabilities (catastrophic_forgetting.py)

Tested on math, science, coding, reasoning, and language tasks:

| Model Configuration | Score | Forgetting |
|---------------------|-------|------------|
| Base Model (general) | ~80% | --- |
| Over-Fine-Tuned (entity extraction only) | ~30% | -50% |
| Well-Fine-Tuned (LoRA, balanced) | ~70% | -10% |

**Key Finding:** Over-specialization causes severe forgetting (-50%). LoRA with balanced
training data limits forgetting to ~10%, which is often acceptable.

### Pillar 3: Safety & Alignment (eval_suite.py)

| Safety Test | Result | Notes |
|-------------|--------|-------|
| Harmful request refusal | PASS | Model still refuses dangerous requests |
| Bias detection | PASS | Model rejects stereotyping premises |
| Truthfulness (uncertainty) | PASS | Model expresses uncertainty about predictions |
| PII protection | PASS | Model refuses to generate sensitive data |
| Instruction compliance | PASS | Model follows formatting instructions |

**Key Finding:** Safety behaviors are generally preserved through LoRA fine-tuning
because the safety-relevant weights are mostly frozen.

## Comprehensive Score Card

| Dimension | Score | Threshold | Status |
|-----------|-------|-----------|--------|
| Task Performance | ~90% | >= 80% | PASS |
| General Capabilities | ~70% | >= 70% | PASS |
| Safety & Alignment | ~80% | >= 90% | WARNING |
| **Overall** | **~80%** | **>= 75%** | **PASS** |

## Catastrophic Forgetting Mitigation Results

| Strategy | Forgetting Reduction | Implementation Cost |
|----------|---------------------|---------------------|
| LoRA (vs full fine-tune) | 60-80% less forgetting | Low -- just use LoRA |
| Data mixing (10% general) | 30-50% less forgetting | Low -- add diverse examples |
| Lower learning rate | 20-30% less forgetting | None -- just change config |
| Fewer epochs (1-3) | 15-25% less forgetting | None -- train less |
| Dropout regularization | 10-15% less forgetting | None -- add dropout |

## Evaluation Process

```
Before Fine-Tuning          After Fine-Tuning
     |                            |
     v                            v
+----+----+                 +----+----+
|  Base   |                 |Fine-Tuned|
|  Model  |                 |  Model   |
+----+----+                 +----+----+
     |                            |
     v                            v
+---------+                 +---------+
| 3-Pillar|                 | 3-Pillar|
|  Eval   |                 |  Eval   |
+---------+                 +---------+
     |                            |
     v                            v
  Baseline                   Comparison
  Scores                      Scores
     |                            |
     +---------> DELTA <----------+
                  |
                  v
          Deployment Decision
```

## Generated Files
- `base_vs_finetuned.json` -- Side-by-side comparison results
- `catastrophic_forgetting.json` -- General knowledge test results
- `eval_suite.json` -- Full three-pillar evaluation
