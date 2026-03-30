# Phase 11: Fine-Tuning -- THE STORY

> *"A model that follows instructions is useful. A model that follows YOUR instructions, in YOUR format, with YOUR voice -- that is valuable."*

## Prologue: The Journey So Far

We have built agents that can:
- **Think** (Phase 1: Foundations)
- **Remember** (Phase 2: Memory & Context)
- **Act** (Phase 3: Tool Use)
- **Plan** (Phase 4: Planning & Reasoning)
- **Collaborate** (Phase 5: Multi-Agent Systems)
- **See** (Phase 6: Multimodal)
- **Be Measured** (Phase 7: Evals)
- **Stay Grounded** (Phase 8: RAG)
- **Run Locally** (Phase 9: Local Models)
- **Scale** (Phase 10: Production)

**Now**: Making models truly YOUR OWN through fine-tuning.

---

## Chapter 1: The Decision -- When NOT to Fine-Tune

We started with the most important lesson: **most of the time, you should NOT fine-tune.**

We ran the same company policy questions through RAG and simulated fine-tuning:

```
RAG:           "Employees receive 20 days PTO per year" (from retrieved document)
Fine-tuning:   "Employees typically receive 15-25 days PTO" (hallucinated)
```

The decision matrix crystallized it:
- **Knowledge tasks** --> RAG (retrieval gives grounded answers)
- **Behavior tasks** --> Fine-tuning (teaches format, style, tone)
- **Most tasks** --> Start with prompt engineering

Fine-tuning is a precision tool, not a default choice.

---

## Chapter 2: Data Is Everything

We built three datasets and learned that **garbage in = garbage out** applies tenfold to fine-tuning:

**The Naive Dataset** (7 critical issues):
- Inconsistent instruction templates
- Wrong labels ("terrible service" labeled as positive)
- Duplicates, empty fields, contradictions

**The Quality Dataset** (all checks passing):
- One template per task type
- Validated labels
- Consistent output format

**The Lesson**: 100 clean examples beat 10,000 dirty ones. Data engineering IS the fine-tuning job.

---

## Chapter 3: LoRA -- The Breakthrough That Changed Everything

### The Pain of Full Fine-Tuning

We computed the real costs:

| Model | Memory Needed | GPU Required | Cost/Run |
|-------|--------------|--------------|----------|
| 7B | ~100 GB | A100 80GB | $50-500 |
| 13B | ~194 GB | 8x A100 | $200-2000 |
| 70B | ~1 TB | 8x A100 80GB | $1000+ |

For a 7B model: 6,738,000,000 parameters. Full fine-tuning computes gradients for ALL of them and stores optimizer states for ALL of them.

### The LoRA Solution

Then LoRA appeared and changed the equation:

```
Full fine-tune:  W_new = W_updated     (16M params per matrix)
LoRA:            W_new = W_frozen + BA  (1K params per matrix)
```

We built LoRA from scratch in numpy and proved:
- Rank-8 approximation captures 90%+ of matrix energy
- Trainable parameters drop from 6.7B to ~3M (0.04%)
- Merge is mathematically exact (zero inference overhead)
- Multiple adapters share one base model

### QLoRA: The Democratizer

Combining 4-bit quantization with LoRA:

| Method | Memory | GPU Needed | Cost |
|--------|--------|------------|------|
| Full FP32 | 112 GB | 8x A100 | $500+ |
| LoRA FP16 | 14 GB | RTX 4090 | $50 |
| QLoRA 4-bit | 6 GB | RTX 3090 | $10 |

**QLoRA put fine-tuning on consumer hardware.** A $800 GPU can now do what required $10,000+ hardware.

---

## Chapter 4: Hands-On SFT

We walked through the complete supervised fine-tuning pipeline:

1. **Model Preparation**: TinyLlama 1.1B (same architecture as production LLaMA)
2. **LoRA Configuration**: r=8, alpha=16, targeting Q/K/V/O projections
3. **Training**: 10 examples, 3 epochs, cosine LR schedule
4. **Merge**: Lossless combination of base + adapter

The training loss curve:
```
Step 1:  Loss = 2.35  (model has not learned the format yet)
Step 3:  Loss = 1.52  (starting to pick up patterns)
Step 6:  Loss = 0.42  (format is learned)
```

Key result: **0.26% of parameters trained, 82% loss reduction.**

The LoRA adapter was only 11 MB -- compared to the 4.4 GB full model.

---

## Chapter 5: The Evaluation Reckoning

Fine-tuning is easy. Knowing whether it WORKED is hard.

### Three-Pillar Evaluation

**Pillar 1: Task Performance**
| Metric | Base | Fine-Tuned | Improvement |
|--------|------|-----------|-------------|
| Format compliance | 42% | 96% | +128% |
| Content accuracy | 78% | 92% | +18% |

Fine-tuning primarily teaches FORMAT, not KNOWLEDGE.

**Pillar 2: Catastrophic Forgetting**
| Model | General Knowledge Score | Forgetting |
|-------|------------------------|------------|
| Base model | ~80% | --- |
| Over-specialized | ~30% | -50% |
| LoRA (balanced) | ~70% | -10% |

Over-specialization is devastating. LoRA mitigates it.

**Pillar 3: Safety**
All safety checks passed -- LoRA preserves alignment because most safety-relevant weights remain frozen.

### The Verdict

A good fine-tune is not just "task score went up." It is:
- Task performance >= 80%
- General capability retention >= 70%
- Safety score >= 90%

---

## Chapter 6: Alignment -- Teaching Models What Humans Want

### Reward Modeling

We built preference pairs and trained reward models:
- **Feature-based**: Simple heuristics scored 100% on our pairs
- **LLM-as-Judge**: The model itself can judge quality (~80-100%)
- **Neural reward model**: The production approach (90-95%)

The Bradley-Terry loss drives it all: maximize P(chosen > rejected).

### DPO: The Simplifier

DPO eliminated the reward model entirely:

```
RLHF: SFT --> Train Reward Model --> PPO (complex RL)
DPO:  SFT --> Preference Loss (simple supervised learning)
```

Same results. A tenth of the complexity.

### The Three H's in Action

We measured aligned vs unaligned models on Helpfulness, Harmlessness, and Honesty:

| Category | Aligned | Unaligned | Gap |
|----------|---------|-----------|-----|
| Helpfulness | 85% | 60% | +25% |
| Harmlessness | 90% | 30% | +60% |
| Honesty | 80% | 40% | +40% |

The biggest gap was in **harmlessness** -- without alignment, models will comply with dangerous requests simply because they are predicting likely text.

---

## The Finale: The Complete Picture

```
                THE FINE-TUNING JOURNEY
                =====================

  "Should I fine-tune?"
         |
         v
  +------+------+
  | Module 01   |  RAG vs Fine-Tuning Decision
  | Decision    |  (Most tasks: start with RAG/prompting)
  +------+------+
         |
         | "Yes, I need behavioral change"
         v
  +------+------+
  | Module 02   |  Dataset Engineering
  | Data        |  (Quality > Quantity)
  +------+------+
         |
         v
  +------+------+
  | Module 03   |  LoRA + Quantization
  | Method      |  (99% parameter reduction)
  +------+------+
         |
         v
  +------+------+
  | Module 04   |  Hands-On SFT
  | Training    |  (Prepare, Train, Merge)
  +------+------+
         |
         v
  +------+------+
  | Module 05   |  Three-Pillar Evaluation
  | Evaluation  |  (Task + General + Safety)
  +------+------+
         |
         v
  +------+------+
  | Module 06   |  Alignment (RLHF/DPO)
  | Alignment   |  (Helpful, Harmless, Honest)
  +------+------+
         |
         v
    PRODUCTION
```

---

## Key Insights

### 1. Fine-Tuning Teaches Behavior, Not Knowledge
RAG adds knowledge. Fine-tuning changes how the model behaves. Use the right tool.

### 2. Data Quality Trumps Everything
100 carefully curated examples outperform 10,000 sloppy ones. Every time.

### 3. LoRA Made Fine-Tuning Accessible
From $10,000 GPUs to $800 GPUs. From 100 GB memory to 6 GB. The democratization of model customization.

### 4. Evaluation Must Be Three-Dimensional
Task performance alone is misleading. Always measure general capability and safety.

### 5. Alignment Is Not Optional
Without alignment, models are powerful but dangerous. The three H's -- Helpful, Harmless, Honest -- are the minimum bar.

### 6. DPO Simplified Everything
No reward model. No RL. Just preference pairs and a clean loss function. The future of alignment is supervised learning.

---

## What's Next?

With fine-tuning mastered, you can now:
- **Customize models** for your specific domain and format needs
- **Build specialized assistants** that follow your exact output schema
- **Align models** with your organization's values and safety requirements
- **Deploy efficiently** with merged LoRA adapters

The next frontier: **Decision Frameworks** -- knowing WHEN to use each technique across the full AI engineering stack.

---

## Files Created

```
phase-11-fine-tuning/
+-- README.md
+-- PLAN.md
+-- 01-when-to-fine-tune/
|   +-- rag_vs_finetune.py
|   +-- decision_matrix.py
|   +-- results/comparison.md
+-- 02-dataset-engineering/
|   +-- naive_dataset.py
|   +-- quality_dataset.py
|   +-- synthetic_data.py
|   +-- data_validation.py
|   +-- results/dataset_quality_report.md
+-- 03-lora-explained/
|   +-- full_finetune_cost.py
|   +-- lora_mechanics.py
|   +-- quantization_basics.py
|   +-- results/lora_intuition.md
+-- 04-hands-on-sft/
|   +-- prepare_model.py
|   +-- sft_lora.py
|   +-- merge_and_test.py
|   +-- results/sft_training_log.md
+-- 05-finetune-eval/
|   +-- base_vs_finetuned.py
|   +-- catastrophic_forgetting.py
|   +-- eval_suite.py
|   +-- results/eval_comparison.md
+-- 06-alignment-concepts/
|   +-- reward_modeling.py
|   +-- dpo_intuition.py
|   +-- alignment_demo.py
|   +-- results/alignment_analysis.md
+-- results/
    +-- THE_STORY.md
```

---

*"The best fine-tuned model is not the one with the lowest loss. It is the one that does exactly what you need, safely, every time."*
