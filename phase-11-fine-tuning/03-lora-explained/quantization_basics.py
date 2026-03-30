"""
Quantization Basics: 4-bit vs 8-bit -- What Gets Lost, What Survives

WHY THIS EXISTS:
Quantization shrinks model weights from 32-bit floats to 8-bit or 4-bit
integers. Combined with LoRA (QLoRA), this lets you fine-tune a 7B model
on a single consumer GPU. But what does quantization actually DO to the
numbers? This module shows you.

THE PROBLEM:
A 7B model in fp32 is ~28 GB. Even loading it requires expensive hardware.
Fine-tuning requires 4x that. We need to make the model smaller.

THE SOLUTION:
Replace float32 weights with int8 or int4 representations. The model
gets 4-8x smaller with surprisingly little quality loss.

RUN THIS:
    python quantization_basics.py

OBSERVE:
- float32 vs float16 vs int8 vs int4 precision and range
- Quantization error increases with fewer bits but stays manageable
- QLoRA combines 4-bit base model with fp16 LoRA adapters
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np


# ── Number Formats Explained ─────────────────────────────────────────

def demonstrate_number_formats():
    """Show the range and precision of different number formats."""
    print("=" * 70)
    print("PART 1: Number Formats -- Range and Precision")
    print("=" * 70)

    formats = {
        "float32 (FP32)": {
            "bits": 32,
            "sign": 1, "exponent": 8, "mantissa": 23,
            "min_positive": 1.175e-38,
            "max_value": 3.403e38,
            "precision": "~7 decimal digits",
            "model_size_7b": "28.0 GB",
        },
        "float16 (FP16)": {
            "bits": 16,
            "sign": 1, "exponent": 5, "mantissa": 10,
            "min_positive": 6.104e-5,
            "max_value": 65504,
            "precision": "~3 decimal digits",
            "model_size_7b": "14.0 GB",
        },
        "bfloat16 (BF16)": {
            "bits": 16,
            "sign": 1, "exponent": 8, "mantissa": 7,
            "min_positive": 1.175e-38,
            "max_value": 3.389e38,
            "precision": "~2 decimal digits",
            "model_size_7b": "14.0 GB",
        },
        "int8 (INT8)": {
            "bits": 8,
            "sign": 1, "exponent": 0, "mantissa": 7,
            "min_positive": 1,
            "max_value": 127,
            "precision": "integer only (256 levels)",
            "model_size_7b": "7.0 GB",
        },
        "int4 (INT4/NF4)": {
            "bits": 4,
            "sign": 1, "exponent": 0, "mantissa": 3,
            "min_positive": 1,
            "max_value": 7,
            "precision": "integer only (16 levels)",
            "model_size_7b": "3.5 GB",
        },
    }

    print(f"\n  {'Format':<20} {'Bits':<6} {'Layout (S/E/M)':<16} {'Range':<25} {'Model Size (7B)'}")
    print(f"  {'-'*20} {'-'*6} {'-'*16} {'-'*25} {'-'*16}")

    for name, info in formats.items():
        layout = f"{info['sign']}/{info['exponent']}/{info['mantissa']}"
        range_str = f"[{info['min_positive']:.0e}, {info['max_value']:.0e}]"
        print(f"  {name:<20} {info['bits']:<6} {layout:<16} {range_str:<25} {info['model_size_7b']}")

    print("""
  KEY INSIGHT: Going from FP32 to INT4 gives 8x compression.
  A 28 GB model becomes 3.5 GB -- fits on a laptop GPU!

  But we lose precision. The question is: does it matter?
""")


# ── Quantization in Action ──────────────────────────────────────────

def quantize_absmax(weights: np.ndarray, bits: int) -> tuple:
    """
    Absmax quantization: scale weights to fit in [-2^(b-1), 2^(b-1)-1].

    This is the simplest quantization scheme:
    1. Find the absolute maximum value
    2. Scale all weights so max maps to the integer range
    3. Round to nearest integer
    4. Store the scale factor for dequantization
    """
    n_levels = 2 ** bits
    max_val = n_levels // 2 - 1  # e.g., 127 for int8

    # Scale factor: maps float range to integer range
    scale = np.max(np.abs(weights)) / max_val

    # Quantize: scale down, round, clip
    quantized = np.clip(np.round(weights / scale), -max_val - 1, max_val)
    quantized = quantized.astype(np.int8 if bits == 8 else np.int8)

    # Dequantize: scale back up
    dequantized = quantized.astype(np.float32) * scale

    return quantized, dequantized, scale


def quantize_zeropoint(weights: np.ndarray, bits: int) -> tuple:
    """
    Zero-point quantization: handles asymmetric weight distributions.

    Better than absmax when weights are not centered around zero.
    """
    n_levels = 2 ** bits
    w_min, w_max = np.min(weights), np.max(weights)

    scale = (w_max - w_min) / (n_levels - 1)
    zero_point = np.round(-w_min / scale)

    quantized = np.clip(np.round(weights / scale + zero_point), 0, n_levels - 1)
    dequantized = (quantized - zero_point) * scale

    return quantized.astype(np.uint8), dequantized.astype(np.float32), scale


def demonstrate_quantization_error():
    """Show quantization error at different bit widths."""
    print("=" * 70)
    print("PART 2: Quantization Error -- What Gets Lost")
    print("=" * 70)

    np.random.seed(42)
    # Simulate typical weight distribution (roughly normal, small values)
    weights = np.random.randn(1000).astype(np.float32) * 0.02

    print(f"\n  Original weights: {len(weights)} values")
    print(f"  Range: [{weights.min():.6f}, {weights.max():.6f}]")
    print(f"  Mean: {weights.mean():.6f}, Std: {weights.std():.6f}")

    print(f"\n  {'Bits':<6} {'Levels':<10} {'Max Error':<14} {'Mean Error':<14} {'RMSE':<14} {'SNR (dB)'}")
    print(f"  {'-'*6} {'-'*10} {'-'*14} {'-'*14} {'-'*14} {'-'*10}")

    results = {}
    for bits in [16, 8, 4, 2]:
        if bits == 16:
            # Simulate fp16 by rounding to fp16 precision
            dequantized = weights.astype(np.float16).astype(np.float32)
            error = np.abs(weights - dequantized)
        else:
            _, dequantized, _ = quantize_absmax(weights, bits)
            error = np.abs(weights - dequantized)

        max_err = np.max(error)
        mean_err = np.mean(error)
        rmse = np.sqrt(np.mean(error ** 2))
        signal_power = np.mean(weights ** 2)
        noise_power = np.mean((weights - dequantized) ** 2)
        snr = 10 * np.log10(signal_power / max(noise_power, 1e-10))

        results[f"{bits}-bit"] = {
            "max_error": float(max_err),
            "mean_error": float(mean_err),
            "rmse": float(rmse),
            "snr_db": float(snr),
        }

        print(f"  {bits:<6} {2**bits:<10} {max_err:<14.8f} {mean_err:<14.8f} {rmse:<14.8f} {snr:<10.1f}")

    print("""
  OBSERVATIONS:
  - FP16: Nearly lossless for typical weight ranges
  - INT8: Very small error -- this is why 8-bit inference works great
  - INT4: Noticeable error but still usable for most tasks
  - INT2: Too much error -- quality degrades significantly

  The sweet spot for fine-tuning is INT4 (QLoRA) or INT8.
""")
    return results


# ── Per-Channel vs Per-Tensor Quantization ───────────────────────────

def demonstrate_quantization_granularity():
    """Show why per-channel quantization is better than per-tensor."""
    print("=" * 70)
    print("PART 3: Quantization Granularity Matters")
    print("=" * 70)

    np.random.seed(42)
    # Simulate a weight matrix with different scales per output channel
    d = 64
    W = np.zeros((d, d), dtype=np.float32)
    for i in range(d):
        # Each row (output channel) has a different scale
        scale = 0.001 + (i / d) * 0.1  # scales from 0.001 to 0.1
        W[i] = np.random.randn(d).astype(np.float32) * scale

    print(f"\n  Weight matrix: {W.shape}")
    print(f"  Row scales range from {np.std(W[0]):.4f} to {np.std(W[-1]):.4f}")
    print(f"  (100x difference between smallest and largest channel!)")

    # Per-tensor quantization (one scale for entire matrix)
    _, W_pertensor, _ = quantize_absmax(W.flatten(), 8)
    W_pertensor = W_pertensor.reshape(W.shape)
    pertensor_error = np.sqrt(np.mean((W - W_pertensor) ** 2))

    # Per-channel quantization (one scale per output row)
    W_perchannel = np.zeros_like(W)
    for i in range(d):
        _, W_perchannel[i], _ = quantize_absmax(W[i], 8)
    perchannel_error = np.sqrt(np.mean((W - W_perchannel) ** 2))

    print(f"\n  INT8 Quantization Comparison:")
    print(f"    Per-tensor RMSE:  {pertensor_error:.8f}")
    print(f"    Per-channel RMSE: {perchannel_error:.8f}")
    print(f"    Improvement:      {pertensor_error/perchannel_error:.1f}x better with per-channel")

    # Show error distribution by channel
    print(f"\n  Error by channel (first 5 and last 5):")
    print(f"  {'Channel':<10} {'Scale':<12} {'Per-Tensor Err':<16} {'Per-Channel Err':<16}")
    print(f"  {'-'*10} {'-'*12} {'-'*16} {'-'*16}")
    for i in list(range(5)) + list(range(d-5, d)):
        pt_err = np.sqrt(np.mean((W[i] - W_pertensor[i]) ** 2))
        pc_err = np.sqrt(np.mean((W[i] - W_perchannel[i]) ** 2))
        print(f"  {i:<10} {np.std(W[i]):<12.6f} {pt_err:<16.8f} {pc_err:<16.8f}")

    print("""
  KEY INSIGHT: Per-tensor quantization wastes precision on small channels.
  The large channels dominate the scale factor, crushing small channels.
  Per-channel (or per-group) quantization gives each channel its own scale.

  Modern quantization (GPTQ, AWQ, bitsandbytes) uses per-group scaling
  with group sizes of 32-128 for even better precision.
""")


# ── QLoRA: The Best of Both Worlds ──────────────────────────────────

def demonstrate_qlora():
    """Show how QLoRA combines 4-bit quantization with LoRA."""
    print("=" * 70)
    print("PART 4: QLoRA -- Quantization + LoRA Combined")
    print("=" * 70)

    print("""
  QLoRA Architecture:
  ==================

  Base Model (frozen, 4-bit quantized):
  +----------------------------------+
  |  W_frozen (INT4)                 |  <-- 3.5 GB for 7B model
  |  - 4-bit NormalFloat (NF4)       |
  |  - Double quantization           |
  |  - Paged optimizer states        |
  +----------------------------------+
            |
            | dequantize on-the-fly
            v
  +----------------------------------+
  |  x @ dequant(W_frozen)           |  <-- Forward pass in fp16/bf16
  |  +                               |
  |  (x @ B @ A) * (alpha/r)        |  <-- LoRA in fp16/bf16
  +----------------------------------+
            |
            v
  +----------------------------------+
  |  LoRA adapters (fp16)            |  <-- ~20 MB trainable
  |  B: (d, r) -- learned           |
  |  A: (r, d) -- learned           |
  +----------------------------------+

  Memory breakdown for 7B QLoRA fine-tuning:
  - Base model (INT4):    ~3.5 GB
  - LoRA adapters (fp16): ~0.02 GB
  - Optimizer states:     ~0.04 GB (only for LoRA params!)
  - Activations:          ~2-4 GB (depends on batch size)
  - TOTAL:                ~6-8 GB  <-- Fits on RTX 3090/4090!
""")

    # Simulate the memory comparison
    configs = {
        "Full FP32 Fine-tune": {"model": 28.0, "grads": 28.0, "optim": 56.0, "total": 112.0},
        "Full FP16 Fine-tune": {"model": 14.0, "grads": 14.0, "optim": 28.0, "total": 56.0},
        "LoRA FP16":           {"model": 14.0, "grads": 0.02, "optim": 0.04, "total": 14.06},
        "QLoRA (4-bit)":       {"model": 3.5,  "grads": 0.02, "optim": 0.04, "total": 3.56},
    }

    print(f"  Memory Comparison for 7B Model Fine-Tuning:")
    print(f"\n  {'Method':<25} {'Model':<10} {'Gradients':<12} {'Optimizer':<12} {'Total':<10} {'GPU Needed'}")
    print(f"  {'-'*25} {'-'*10} {'-'*12} {'-'*12} {'-'*10} {'-'*15}")

    gpu_map = {112.0: "8x A100 80GB", 56.0: "A100 80GB", 14.06: "RTX 4090", 3.56: "RTX 3090"}

    for method, mem in configs.items():
        gpu = "RTX 3090" if mem["total"] < 20 else "RTX 4090" if mem["total"] < 24 else "A100 80GB" if mem["total"] < 80 else "8x A100"
        print(f"  {method:<25} {mem['model']:<10.1f} {mem['grads']:<12.2f} {mem['optim']:<12.2f} {mem['total']:<10.2f} {gpu}")

    print("""
  QLoRA makes fine-tuning accessible to everyone:
  - 7B model: RTX 3090 ($800) instead of A100 ($10,000+)
  - 13B model: RTX 4090 ($1,500) instead of A100 80GB
  - Quality loss from 4-bit quantization: typically <1% on benchmarks

  --> Next module: Hands-on SFT with actual model fine-tuning.
""")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    """Run all quantization demonstrations."""
    demonstrate_number_formats()
    quant_results = demonstrate_quantization_error()
    demonstrate_quantization_granularity()
    demonstrate_qlora()

    # Save results
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    output = {
        "quantization_error": quant_results,
        "qlora_memory_7b": {
            "base_model_int4_gb": 3.5,
            "lora_adapters_fp16_gb": 0.02,
            "optimizer_states_gb": 0.04,
            "total_gb": 3.56,
            "gpu_needed": "RTX 3090 (24GB)",
        },
    }

    with open(results_dir / "quantization_basics.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"Results saved to {results_dir / 'quantization_basics.json'}")


if __name__ == "__main__":
    main()
