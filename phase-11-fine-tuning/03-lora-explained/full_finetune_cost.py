"""
Full Fine-Tuning: Why It Is Prohibitively Expensive

WHY THIS EXISTS:
Before understanding LoRA, you need to feel the PAIN of full fine-tuning.
This module does the math on what it actually costs to update every single
parameter in a modern language model.

THE PROBLEM:
A 7B parameter model has 7,000,000,000 weights. Full fine-tuning means
computing gradients for ALL of them and storing optimizer states for ALL
of them. This requires 4-8x the model size in GPU memory.

THE SOLUTION:
Understand the numbers so LoRA (next module) feels like a miracle.

RUN THIS:
    python full_finetune_cost.py

OBSERVE:
- Memory requirements scale linearly with parameter count
- Optimizer states (Adam) TRIPLE the memory requirement
- Even a small 7B model needs about 112 GB for full fine-tuning
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np


# ── Model Sizes in the Wild ──────────────────────────────────────────

MODEL_CATALOG = {
    "GPT-2 Small":       {"params_m": 124,     "layers": 12,  "hidden": 768,   "heads": 12},
    "GPT-2 Large":       {"params_m": 774,     "layers": 36,  "hidden": 1280,  "heads": 20},
    "LLaMA-2 7B":        {"params_m": 6738,    "layers": 32,  "hidden": 4096,  "heads": 32},
    "LLaMA-2 13B":       {"params_m": 13015,   "layers": 40,  "hidden": 5120,  "heads": 40},
    "LLaMA-2 70B":       {"params_m": 68976,   "layers": 80,  "hidden": 8192,  "heads": 64},
    "Mistral 7B":        {"params_m": 7242,    "layers": 32,  "hidden": 4096,  "heads": 32},
    "GPT-4 (estimated)": {"params_m": 1760000, "layers": 120, "hidden": 12288, "heads": 96},
}


# ── Memory Math ──────────────────────────────────────────────────────

def bytes_to_human(num_bytes: float) -> str:
    """Convert bytes to human-readable format."""
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if abs(num_bytes) < 1024:
            return f"{num_bytes:.1f} {unit}"
        num_bytes /= 1024
    return f"{num_bytes:.1f} PB"


def compute_memory_requirements(params_millions: float) -> dict:
    """
    Calculate memory needed for full fine-tuning.

    The math for FP32 training:
      weights (4B) + gradients (4B) + adam_m (4B) + adam_v (4B) = 16 bytes/param

    Mixed precision is similar:
      fp16 weights (2B) + fp16 grads (2B) + fp32 master (4B) +
      fp32 adam_m (4B) + fp32 adam_v (4B) = 16 bytes/param
    """
    num_params = params_millions * 1e6

    # FP32: weights + gradients + adam momentum + adam variance
    fp32_weights    = num_params * 4
    fp32_gradients  = num_params * 4
    fp32_optimizer  = num_params * 8   # momentum + variance
    fp32_total      = fp32_weights + fp32_gradients + fp32_optimizer

    # Mixed precision: fp16 weights/grads + fp32 master + fp32 optimizer
    mp_weights      = num_params * 2
    mp_gradients    = num_params * 2
    mp_master       = num_params * 4
    mp_optimizer    = num_params * 8
    mp_total        = mp_weights + mp_gradients + mp_master + mp_optimizer

    return {
        "num_params": int(num_params),
        "fp32": {
            "weights": fp32_weights,
            "gradients": fp32_gradients,
            "optimizer": fp32_optimizer,
            "total": fp32_total,
            "bytes_per_param": 16,
        },
        "mixed_precision": {
            "weights_fp16": mp_weights,
            "gradients_fp16": mp_gradients,
            "master_fp32": mp_master,
            "optimizer_fp32": mp_optimizer,
            "total": mp_total,
            "bytes_per_param": 16,
        },
    }


# ── GPU Comparison ───────────────────────────────────────────────────

GPU_SPECS = {
    "RTX 3090":     {"vram_gb": 24,   "cloud_hr": 0.80},
    "RTX 4090":     {"vram_gb": 24,   "cloud_hr": 1.20},
    "A100 40GB":    {"vram_gb": 40,   "cloud_hr": 3.50},
    "A100 80GB":    {"vram_gb": 80,   "cloud_hr": 5.00},
    "H100 80GB":    {"vram_gb": 80,   "cloud_hr": 8.00},
    "8x A100 80GB": {"vram_gb": 640,  "cloud_hr": 40.00},
    "8x H100 80GB": {"vram_gb": 640,  "cloud_hr": 64.00},
}


def can_fit_on_gpu(total_memory_bytes: float, gpu_vram_gb: float) -> dict:
    """Check if training fits on GPU (reserving 20% for activations/overhead)."""
    total_gb = total_memory_bytes / (1024 ** 3)
    usable_vram = gpu_vram_gb * 0.80
    fits = total_gb <= usable_vram
    return {
        "fits": fits,
        "required_gb": round(total_gb, 1),
        "available_gb": gpu_vram_gb,
        "utilization_pct": round((total_gb / gpu_vram_gb) * 100, 1),
    }


# ── Matrix Math Demonstration ────────────────────────────────────────

def demonstrate_weight_matrix_sizes():
    """
    Show the actual weight matrices inside a transformer layer.
    This is what full fine-tuning updates -- ALL of these.
    """
    print("\n" + "=" * 70)
    print("INSIDE A TRANSFORMER LAYER: Weight Matrix Sizes")
    print("=" * 70)

    hidden = 4096
    intermediate = 11008

    matrices = {
        "Q projection (Wq)":      (hidden, hidden),
        "K projection (Wk)":      (hidden, hidden),
        "V projection (Wv)":      (hidden, hidden),
        "Output projection (Wo)": (hidden, hidden),
        "Gate projection (Wg)":   (hidden, intermediate),
        "Up projection (Wu)":     (hidden, intermediate),
        "Down projection (Wd)":   (intermediate, hidden),
        "LayerNorm 1":            (hidden,),
        "LayerNorm 2":            (hidden,),
    }

    total_params_per_layer = 0
    print(f"\n  For LLaMA-2 7B (hidden_size={hidden}, intermediate={intermediate}):")
    print(f"\n  {'Matrix':<30} {'Shape':<20} {'Parameters':<15} {'Memory (fp32)'}")
    print(f"  {'-'*30} {'-'*20} {'-'*15} {'-'*15}")

    for name, shape in matrices.items():
        params = shape[0] * shape[1] if len(shape) == 2 else shape[0]
        mem = params * 4
        total_params_per_layer += params
        print(f"  {name:<30} {str(shape):<20} {params:>12,}   {bytes_to_human(mem):>12}")

    total_mem = total_params_per_layer * 4
    print(f"  {'-'*30} {'-'*20} {'-'*15} {'-'*15}")
    print(f"  {'TOTAL PER LAYER':<30} {'':<20} {total_params_per_layer:>12,}   {bytes_to_human(total_mem):>12}")

    num_layers = 32
    total_all_layers = total_params_per_layer * num_layers
    print(f"\n  With {num_layers} layers: {total_all_layers:,} parameters")
    print(f"  Plus embeddings + head: ~{int(6738e6 - total_all_layers):,} more")
    print(f"  Grand total: ~6,738,000,000 parameters")

    print("""
  FULL FINE-TUNING updates EVERY SINGLE ONE of these parameters.
  That is 6.7 BILLION gradient computations per training step.
  That is 6.7 BILLION optimizer state values to store.

  This is why LoRA exists -- we need a shortcut.
""")

    # Numpy demonstration
    print("=" * 70)
    print("NUMPY DEMO: A Single Attention Weight Matrix")
    print("=" * 70)

    np.random.seed(42)
    small_dim = 16
    W = np.random.randn(small_dim, small_dim).astype(np.float32) * 0.02

    print(f"\n  Simulated Wq matrix ({small_dim}x{small_dim}) -- first 8x8 corner:")
    print()
    for i in range(8):
        row = "    "
        for j in range(8):
            row += f"{W[i, j]:>8.4f}"
        print(row)
    print(f"    ... ({small_dim}x{small_dim} = {small_dim**2} values total)")

    print(f"\n  At real scale (4096x4096):")
    print(f"  - {4096*4096:,} parameters in THIS ONE MATRIX")
    print(f"  - {bytes_to_human(4096*4096*4)} of memory (fp32)")
    print(f"  - Full fine-tuning computes a gradient for EACH of these")
    print(f"  - And stores 2 optimizer states for EACH of these")
    print(f"  - Repeat for ALL {len(matrices)} matrices in ALL 32 layers")


# ── Training Cost Estimation ─────────────────────────────────────────

def estimate_training_cost(params_millions: float, dataset_size: int,
                           epochs: int, gpu_cost_per_hr: float) -> dict:
    """
    Estimate wall-clock time and dollar cost for full fine-tuning.

    Rough formula:
    - FLOPS per token ~ 6 * num_params (forward = 2N, backward = 4N)
    - A100 throughput ~ 312 TFLOPS (theoretical fp16)
    - Practical utilization ~ 50% of theoretical (MFU)
    """
    num_params = params_millions * 1e6
    tokens_per_example = 512
    total_tokens = dataset_size * epochs * tokens_per_example

    total_flops = 6 * num_params * total_tokens
    practical_flops_per_sec = 312e12 * 0.5

    seconds = total_flops / practical_flops_per_sec
    hours = seconds / 3600
    cost = hours * gpu_cost_per_hr

    return {
        "total_tokens": total_tokens,
        "total_flops": total_flops,
        "estimated_hours": round(hours, 2),
        "estimated_cost_usd": round(cost, 2),
    }


# ── Main Demonstration ──────────────────────────────────────────────

def demonstrate_full_finetune_cost():
    """Run the complete cost analysis."""
    print("=" * 70)
    print("FULL FINE-TUNING: The Cost of Updating Every Parameter")
    print("=" * 70)

    # Part 1: Memory requirements
    print("\n" + "=" * 70)
    print("PART 1: Memory Requirements by Model Size")
    print("=" * 70)

    print(f"\n  {'Model':<22} {'Params':<12} {'FP32 Total':<14} {'Mixed Prec':<14} {'B/param'}")
    print(f"  {'-'*22} {'-'*12} {'-'*14} {'-'*14} {'-'*7}")

    all_results = {}
    for name, spec in MODEL_CATALOG.items():
        mem = compute_memory_requirements(spec["params_m"])
        fp32_h = bytes_to_human(mem["fp32"]["total"])
        mp_h = bytes_to_human(mem["mixed_precision"]["total"])
        p = spec["params_m"]
        ps = f"{p/1000:.1f}B" if p >= 1000 else f"{p}M"
        print(f"  {name:<22} {ps:<12} {fp32_h:<14} {mp_h:<14} {mem['fp32']['bytes_per_param']}")
        all_results[name] = mem

    # Part 2: GPU fit check
    print("\n" + "=" * 70)
    print("PART 2: Can It Fit on Your GPU? (Mixed Precision)")
    print("=" * 70)

    target_models = ["GPT-2 Small", "LLaMA-2 7B", "LLaMA-2 13B", "LLaMA-2 70B"]
    target_gpus = ["RTX 4090", "A100 40GB", "A100 80GB", "8x A100 80GB"]

    header = f"\n  {'Model':<18}"
    for gpu in target_gpus:
        header += f" {gpu:<16}"
    print(header)
    print(f"  {'-'*18}" + f" {'-'*16}" * len(target_gpus))

    for model_name in target_models:
        if model_name not in all_results:
            continue
        mem = all_results[model_name]
        row = f"  {model_name:<18}"
        for gpu_name in target_gpus:
            gpu = GPU_SPECS[gpu_name]
            fit = can_fit_on_gpu(mem["mixed_precision"]["total"], gpu["vram_gb"])
            symbol = "YES" if fit["fits"] else "NO"
            row += f" {symbol:>3} ({fit['required_gb']}GB)  "
        print(row)

    print("""
  KEY INSIGHT: Even a small 7B model needs ~100 GB for full fine-tuning.
  That means you need AT MINIMUM an A100 80GB, and even that is tight.
  For 70B? You need a multi-GPU setup costing $40+/hour in the cloud.
""")

    # Part 3: Weight matrix internals
    demonstrate_weight_matrix_sizes()

    # Part 4: Training cost estimation
    print("\n" + "=" * 70)
    print("PART 3: Dollar Cost of Full Fine-Tuning")
    print("=" * 70)

    scenarios = [
        {"model": "GPT-2 Small", "dataset": 10000, "epochs": 3},
        {"model": "LLaMA-2 7B",  "dataset": 10000, "epochs": 3},
        {"model": "LLaMA-2 13B", "dataset": 10000, "epochs": 3},
        {"model": "LLaMA-2 70B", "dataset": 10000, "epochs": 3},
    ]

    print(f"\n  Scenario: 10,000 examples, 3 epochs, avg 512 tokens/example")
    print(f"  GPU: A100 80GB @ $5.00/hr\n")
    print(f"  {'Model':<22} {'Total Tokens':<15} {'Est. Hours':<12} {'Est. Cost'}")
    print(f"  {'-'*22} {'-'*15} {'-'*12} {'-'*12}")

    for scenario in scenarios:
        spec = MODEL_CATALOG[scenario["model"]]
        cost = estimate_training_cost(
            params_millions=spec["params_m"],
            dataset_size=scenario["dataset"],
            epochs=scenario["epochs"],
            gpu_cost_per_hr=5.00,
        )
        print(f"  {scenario['model']:<22} {cost['total_tokens']:>12,}   "
              f"{cost['estimated_hours']:>8.1f}h    ${cost['estimated_cost_usd']:>8.2f}")

    # Part 5: The punchline
    print("""
======================================================================
THE PUNCHLINE: Why Full Fine-Tuning Is Usually Wrong
======================================================================

  For a 7B model with 10K examples:
  - Memory: ~100 GB (need expensive GPU)
  - Time: Hours to days
  - Cost: $50-500 depending on setup
  - Risk: Catastrophic forgetting of general knowledge
  - All parameters change: Hard to debug what went wrong

  And here is the kicker:
  MOST of those 7 billion parameters do not need to change.

  Research shows that the intrinsic dimensionality of fine-tuning
  is MUCH lower than the full parameter count. You can achieve 90-99%
  of full fine-tuning performance by updating less than 1% of parameters.

  That insight is called LoRA.

  --> Next: Run lora_mechanics.py to see HOW LoRA achieves this.
""")

    # Save results
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    output = {"model_memory_requirements": {}}
    for name, mem in all_results.items():
        output["model_memory_requirements"][name] = {
            "params": mem["num_params"],
            "fp32_total_bytes": mem["fp32"]["total"],
            "mixed_precision_total_bytes": mem["mixed_precision"]["total"],
        }

    with open(results_dir / "full_finetune_cost.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {results_dir / 'full_finetune_cost.json'}")


if __name__ == "__main__":
    demonstrate_full_finetune_cost()
