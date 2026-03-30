# L11: LoRA and QLoRA Fundamentals

## Objective

Build first-principles intuition for model adaptation by quantifying full fine-tuning cost, deriving LoRA mechanics, and explaining why QLoRA changes memory feasibility.

## Timebox (90 minutes)

1. 10 min: first-principles framing (full tune cost and constraints)
2. 55 min: run LoRA/QLoRA mechanics and optional SFT workflow
3. 15 min: write evidence and metrics artifacts
4. 10 min: checkoff and reflection

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L11
```

Manual command sequence:

```bash
python3 interview-prep/run_module.py phase-11-fine-tuning/03-lora-explained/full_finetune_cost.py
python3 interview-prep/run_module.py phase-11-fine-tuning/03-lora-explained/lora_mechanics.py
python3 interview-prep/run_module.py phase-11-fine-tuning/03-lora-explained/quantization_basics.py
python3 interview-prep/run_module.py phase-11-fine-tuning/04-hands-on-sft/sft_lora.py
python3 interview-prep/run_module.py phase-11-fine-tuning/04-hands-on-sft/merge_and_test.py
```

`sft_lora.py` and `merge_and_test.py` are optional so the lab remains portable across lower-resource environments.

## Required Artifacts

- `labs/results/L11/lora_qlora_fundamentals.md`
- `labs/results/L11/lora_qlora_metrics.json`
- `labs/results/L11/checkoff.json`

## Pass Gate

- Explains LoRA update equation `W + BA * alpha/r` and why trainable parameter count drops.
- Explains QLoRA as 4-bit frozen base + LoRA adapters and the memory/quality tradeoff.
- Includes a decision table for `Prompting vs RAG vs LoRA vs QLoRA` under concrete constraints.
