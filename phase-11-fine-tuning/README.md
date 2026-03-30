# Phase 11: Fine-Tuning & Model Adaptation

> **Key Insight:** "Fine-tuning changes what the model IS. RAG changes what the model SEES. Most of the time, you want RAG."

## The Story

You have a powerful pre-trained model. It knows language, reasoning, and the world. But it does not know YOUR world -- your company's tone, your domain's jargon, your task's exact format.

You have three options:

1. **Prompt Engineering** -- Instruct the model at inference time. Cheap, fast, fragile.
2. **RAG** -- Give the model reference material at inference time. Flexible, updatable, requires infrastructure.
3. **Fine-Tuning** -- Change the model's weights permanently. Expensive, powerful, risky.

Most engineers jump to fine-tuning too early. This phase teaches you WHEN fine-tuning is the right answer, HOW to do it responsibly, and WHY the alternatives often win.

## The Narrative Arc

| Module | Topic | The "Aha!" Moment |
|--------|-------|-------------------|
| 01 | When to Fine-Tune | "I was about to fine-tune when RAG was the answer." |
| 02 | Dataset Engineering | "Garbage in, garbage out. My dataset quality matters more than my model size." |
| 03 | LoRA Explained | "I can fine-tune a 7B model by only training 0.1% of its parameters." |
| 04 | Hands-On SFT | "I just fine-tuned a real model on my laptop." |
| 05 | Fine-Tune Evaluation | "My fine-tuned model aced my task but forgot how to do math." |
| 06 | Alignment Concepts | "RLHF and DPO are just teaching the model human preferences." |

## Prerequisites

- Completed Phases 1-10 (especially Phase 10: Advanced RAG)
- Ollama running locally with `llama3.2` model
- Python 3.10+

### Hardware & Library Notes

**Most modules run without a GPU.** Modules 01, 02, 05, and 06 use OllamaClient or pure Python/numpy.

**Module 03 (LoRA Explained)** is pure numpy -- no ML libraries needed. It teaches the math from scratch.

**Module 04 (Hands-On SFT)** is the exception. It uses Hugging Face `transformers`, `peft`, and `trl` for real fine-tuning:
- Needs ~8GB RAM minimum
- Downloads TinyLlama-1.1B (~2GB)
- Works on CPU (slow) or GPU (fast)
- **Gracefully degrades**: if libraries are not installed, it prints explanations and shows pre-computed results

To install the optional dependencies for Module 04:
```bash
pip install transformers peft trl datasets bitsandbytes accelerate
```

## Module Details

### 01 - When to Fine-Tune
The decision framework. Run the same task with RAG and simulated fine-tuning. See why RAG often wins. Use the decision matrix to evaluate your own use case.

### 02 - Dataset Engineering
Your fine-tuning is only as good as your data. See a bad dataset, fix it, then use an LLM to generate synthetic training data from seed examples. Validate everything.

### 03 - LoRA Explained (Pure Numpy)
Full fine-tuning updates millions of parameters. LoRA decomposes weight updates into tiny low-rank matrices, cutting trainable parameters by 125x. See the math, touch the matrices, understand why it works.

### 04 - Hands-On SFT
Actually fine-tune TinyLlama-1.1B with LoRA on 10 instruction-response pairs. Watch the loss drop. Merge the adapter back. Test the result. If you lack the libraries, read the walkthrough with pre-computed results.

### 05 - Fine-Tune Evaluation
Your fine-tuned model is better at your task. But did it forget everything else? Test for catastrophic forgetting. Build an eval suite that checks both domain skill and general capability.

### 06 - Alignment Concepts
Pre-training teaches language. Fine-tuning teaches tasks. Alignment teaches values. Understand reward modeling, DPO, and why aligned models behave the way they do.

## Key Takeaways

1. **Fine-tuning is a last resort, not a first instinct.** Prompt engineering and RAG solve most problems cheaper.
2. **Dataset quality trumps dataset size.** 100 perfect examples beat 10,000 noisy ones.
3. **LoRA makes fine-tuning accessible.** You do not need a cluster of A100s anymore.
4. **Catastrophic forgetting is real.** Always eval on general tasks, not just your target domain.
5. **Alignment is not optional.** A capable but misaligned model is worse than a less capable aligned one.

## Summary Q&A

**Q: When should I fine-tune instead of using RAG?**
A: When you need to change the model's behavior, tone, or format -- not just its knowledge. RAG adds knowledge. Fine-tuning changes personality.

**Q: How much data do I need?**
A: For LoRA SFT, as few as 50-100 high-quality examples can shift behavior. Quality matters more than quantity.

**Q: Will fine-tuning break my model?**
A: It can. Catastrophic forgetting means the model gets better at your task but worse at everything else. Always measure both.

**Q: What is the difference between SFT, RLHF, and DPO?**
A: SFT (Supervised Fine-Tuning) teaches from examples. RLHF uses a reward model trained on human preferences. DPO skips the reward model and optimizes preferences directly. Each adds a layer of alignment.

**Q: Do I need a GPU?**
A: For understanding (Modules 01-03, 05-06), no. For actually training (Module 04), a GPU helps but TinyLlama can train on CPU with patience.

## What's Next

Phase 12 takes the models you have built and tuned and makes them **stream and respond asynchronously** -- the infrastructure that turns a notebook demo into a production chat interface.

---

*Run the modules in order. Each builds on the last. Start with `01-when-to-fine-tune/rag_vs_finetune.py`.*
