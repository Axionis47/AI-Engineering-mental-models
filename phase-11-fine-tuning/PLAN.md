# Phase 11: Fine-Tuning & Model Adaptation -- Plan

## Learning Objective

By the end of this phase, engineers will be able to:
1. Decide whether to use prompting, RAG, or fine-tuning for a given problem
2. Build and validate high-quality fine-tuning datasets
3. Explain LoRA mechanics using linear algebra intuition
4. Fine-tune a small model with LoRA (or understand the process from pre-computed results)
5. Evaluate fine-tuned models for both task performance and catastrophic forgetting
6. Explain alignment techniques (RLHF, DPO) and their role in model behavior

## Module Progression

```
01-when-to-fine-tune     "Should I even do this?"
        |
02-dataset-engineering   "If yes, data quality is everything."
        |
03-lora-explained        "How do I afford it? LoRA."
        |
04-hands-on-sft          "Let me actually do it."
        |
05-finetune-eval         "Did it work? What did it break?"
        |
06-alignment-concepts    "Beyond task performance: values."
```

## Module Breakdown

### Module 01: When to Fine-Tune
- **Files:** `rag_vs_finetune.py`, `decision_matrix.py`
- **Dependencies:** OllamaClient, llama3.2
- **Key Lesson:** RAG changes what the model sees. Fine-tuning changes what the model is. Use RAG first.
- **Output:** `results/comparison.md`

### Module 02: Dataset Engineering
- **Files:** `naive_dataset.py`, `quality_dataset.py`, `synthetic_data.py`, `data_validation.py`
- **Dependencies:** OllamaClient (for synthetic_data.py only)
- **Key Lesson:** 100 clean examples > 10,000 messy ones
- **Output:** `results/dataset_quality_report.md`

### Module 03: LoRA Explained
- **Files:** `full_finetune_cost.py`, `lora_mechanics.py`, `quantization_basics.py`
- **Dependencies:** numpy only (NO ML libraries)
- **Key Lesson:** W + AB approximates fine-tuned W' with 125x fewer parameters
- **Output:** `results/lora_intuition.md`

### Module 04: Hands-On SFT
- **Files:** `prepare_model.py`, `sft_lora.py`, `merge_and_test.py`
- **Dependencies:** transformers, peft, trl (optional -- graceful degradation)
- **Key Lesson:** Fine-tuning is not magic. It is gradient descent on your data.
- **Output:** `results/sft_training_log.md`

### Module 05: Fine-Tune Evaluation
- **Files:** `base_vs_finetuned.py`, `catastrophic_forgetting.py`, `eval_suite.py`
- **Dependencies:** OllamaClient
- **Key Lesson:** A model that aces your task but forgets general knowledge is broken.
- **Output:** `results/eval_comparison.md`

### Module 06: Alignment Concepts
- **Files:** `reward_modeling.py`, `dpo_intuition.py`, `alignment_demo.py`
- **Dependencies:** numpy/sklearn (reward model), OllamaClient (alignment demo)
- **Key Lesson:** Alignment teaches preferences, not tasks.
- **Output:** `results/alignment_analysis.md`

## Time Estimates

| Module | Estimated Time | GPU Needed? |
|--------|---------------|-------------|
| 01 | 20 min | No |
| 02 | 25 min | No |
| 03 | 20 min | No |
| 04 | 30-45 min | Optional |
| 05 | 20 min | No |
| 06 | 25 min | No |

## Success Criteria

- [ ] Can articulate when fine-tuning beats RAG (and vice versa)
- [ ] Can build a dataset that passes quality validation
- [ ] Can explain LoRA rank, why low-rank works, and parameter savings
- [ ] Can run (or trace through) an SFT training loop
- [ ] Can detect catastrophic forgetting in eval results
- [ ] Can explain the difference between SFT, RLHF, and DPO
