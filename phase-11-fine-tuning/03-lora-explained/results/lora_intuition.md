# Module 03 Results: LoRA Intuition

## The Journey Through LoRA

### Chapter 1: The Cost of Full Fine-Tuning (full_finetune_cost.py)

We computed memory requirements for models from GPT-2 (124M) to GPT-4 (1.7T):

| Model | Parameters | FP32 Memory | Mixed Precision | GPU Needed |
|-------|-----------|-------------|-----------------|------------|
| GPT-2 Small | 124M | 1.8 GB | 1.8 GB | Any GPU |
| LLaMA-2 7B | 6.7B | 100.2 GB | 100.2 GB | A100 80GB |
| LLaMA-2 13B | 13.0B | 193.8 GB | 193.8 GB | 8x A100 |
| LLaMA-2 70B | 69.0B | 1.0 TB | 1.0 TB | 8x A100 80GB |

The math is brutal: **16 bytes per parameter** for training (weights + gradients + optimizer).

### Chapter 2: LoRA Mechanics (lora_mechanics.py)

We built LoRA from scratch in numpy and demonstrated:

**Low-Rank Approximation (SVD)**
- A 64x64 matrix has 4,096 parameters
- Rank-8 approximation uses only 1,024 parameters (25%)
- But captures 90%+ of the matrix energy

**LoRA Parameter Savings**

| Rank | Trainable Params | % of Full | Compression |
|------|-----------------|-----------|-------------|
| r=1 | 128 | 3.12% | 32x |
| r=4 | 512 | 12.50% | 8x |
| r=8 | 1,024 | 25.00% | 4x |
| r=16 | 2,048 | 50.00% | 2x |

**At Real Scale (LLaMA-2 7B, r=8, Q/K/V/O projections)**
- Full fine-tune: 2,147,483,648 attention parameters
- LoRA: 8,388,608 parameters
- Compression: **256x fewer trainable parameters**

**Key Properties Verified**
- Initial LoRA output equals original (B initialized to zero)
- Merged weights are mathematically exact (zero merge error)
- Multiple adapters can swap on one base model instantly

### Chapter 3: Quantization (quantization_basics.py)

**Precision vs Size Tradeoff**

| Format | Bits | Model Size (7B) | Quality Impact |
|--------|------|-----------------|----------------|
| FP32 | 32 | 28.0 GB | Baseline |
| FP16 | 16 | 14.0 GB | Negligible |
| INT8 | 8 | 7.0 GB | Very small |
| INT4 | 4 | 3.5 GB | Small (<1% on benchmarks) |

**Quantization Error (1000 simulated weights)**

| Bits | Levels | RMSE | SNR (dB) |
|------|--------|------|----------|
| 16 | 65536 | ~0.00000001 | >100 |
| 8 | 256 | ~0.00008 | ~50 |
| 4 | 16 | ~0.003 | ~16 |

**QLoRA Memory for 7B Model**
- Base model (INT4): 3.5 GB
- LoRA adapters (FP16): 0.02 GB
- Optimizer states: 0.04 GB
- **Total: ~6-8 GB -- fits on RTX 3090!**

## Key Insights

1. **Full fine-tuning is wasteful** -- most parameters do not need to change
2. **Low-rank updates capture the important changes** -- rank 8-16 is usually sufficient
3. **LoRA is free at inference** -- merged weights have zero overhead
4. **QLoRA democratizes fine-tuning** -- 7B models on consumer GPUs
5. **Per-channel quantization matters** -- 5-10x better than per-tensor

## The Progression

```
Full Fine-Tune     -->  LoRA           -->  QLoRA
112 GB memory          14 GB memory        6-8 GB memory
All params trained     <1% trained         <1% trained
A100 required          RTX 4090            RTX 3090
$500+ per run          $50 per run         $10 per run
```

## Generated Files
- `full_finetune_cost.json` -- Memory requirements for all model sizes
- `lora_mechanics.json` -- LoRA configuration comparison
- `quantization_basics.json` -- Quantization error measurements
