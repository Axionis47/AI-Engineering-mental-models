"""
LoRA From Scratch: Low-Rank Decomposition in NumPy

WHY THIS EXISTS:
LoRA (Low-Rank Adaptation) is the single most important technique in
practical fine-tuning. This module builds it from first principles using
only numpy -- no frameworks, no magic, just linear algebra.

THE PROBLEM:
Full fine-tuning updates a weight matrix W (4096 x 4096 = 16M params).
That is expensive and risks catastrophic forgetting.

THE SOLUTION:
Instead of updating W directly, freeze W and learn a small delta:
  W_new = W_frozen + B @ A
where B is (d, r) and A is (r, d), with r << d.
For r=8 and d=4096: only 65,536 params instead of 16,777,216 (0.39%).

RUN THIS:
    python lora_mechanics.py

OBSERVE:
- Low-rank matrices capture most of the important structure
- Rank r controls the expressiveness vs efficiency tradeoff
- LoRA reduces trainable parameters by 99%+
- The merged result is mathematically equivalent to a full update
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np


# ── The Core Idea: Low-Rank Decomposition ────────────────────────────

def demonstrate_low_rank_approximation():
    """
    Show that most matrices can be well-approximated by low-rank versions.
    This is the mathematical foundation of LoRA.
    """
    print("=" * 70)
    print("PART 1: Why Low-Rank Works -- SVD Demonstration")
    print("=" * 70)

    np.random.seed(42)

    # Create a weight matrix that simulates a pre-trained layer
    # Real weight matrices tend to have low effective rank
    d = 64  # scaled down from 4096 for visualization
    W = np.random.randn(d, d).astype(np.float32) * 0.02

    # Add some structure (real weights have patterns from pre-training)
    structure = np.outer(np.random.randn(d), np.random.randn(d)) * 0.1
    W = W + structure

    # SVD decomposition: W = U @ diag(S) @ Vt
    U, S, Vt = np.linalg.svd(W, full_matrices=False)

    print(f"\n  Original matrix W: {W.shape} ({W.size:,} parameters)")
    print(f"\n  Singular values (first 20 of {len(S)}):")
    print(f"  {np.array2string(S[:20], precision=4, separator=', ')}")

    # Show how much energy is captured by top-k singular values
    total_energy = np.sum(S ** 2)
    print(f"\n  Energy captured by rank-k approximation:")
    print(f"  {'Rank':<8} {'Parameters':<15} {'% of Full':<12} {'Energy Captured':<18} {'Reconstruction Error'}")
    print(f"  {'-'*8} {'-'*15} {'-'*12} {'-'*18} {'-'*20}")

    for rank in [1, 2, 4, 8, 16, 32, 64]:
        if rank > d:
            break
        # Reconstruct with top-k singular values
        W_approx = U[:, :rank] @ np.diag(S[:rank]) @ Vt[:rank, :]
        energy_captured = np.sum(S[:rank] ** 2) / total_energy * 100
        error = np.linalg.norm(W - W_approx) / np.linalg.norm(W) * 100
        params = rank * d + rank * d  # B is (d, r), A is (r, d)
        pct = params / (d * d) * 100

        print(f"  {rank:<8} {params:<15,} {pct:<12.1f}% {energy_captured:<18.2f}% {error:<20.2f}%")

    print("""
  KEY INSIGHT: With rank 8 (just 12.5% of parameters), we capture
  most of the matrix's structure. This is why LoRA works -- the
  "important" updates during fine-tuning live in a low-rank subspace.
""")


# ── LoRA Implementation From Scratch ────────────────────────────────

class LoRALayer:
    """
    A LoRA adapter implemented in pure numpy.

    The idea:
    - W_original is frozen (no gradients)
    - We learn two small matrices B and A
    - Output = x @ W_original + (x @ B @ A) * (alpha / r)
    - At inference, merge: W_merged = W_original + B @ A * (alpha / r)
    """

    def __init__(self, d_in: int, d_out: int, rank: int = 8, alpha: float = 16.0):
        self.d_in = d_in
        self.d_out = d_out
        self.rank = rank
        self.alpha = alpha
        self.scaling = alpha / rank

        # Frozen pre-trained weight
        np.random.seed(42)
        self.W_frozen = np.random.randn(d_in, d_out).astype(np.float32) * 0.02

        # LoRA matrices -- these are what we train
        # B is initialized to zero (so initial output = original output)
        # A is initialized with random values (Kaiming-style)
        self.B = np.zeros((d_in, rank), dtype=np.float32)
        self.A = np.random.randn(rank, d_out).astype(np.float32) * 0.01

    def forward(self, x: np.ndarray) -> np.ndarray:
        """Forward pass: original output + LoRA delta."""
        original_output = x @ self.W_frozen
        lora_output = (x @ self.B @ self.A) * self.scaling
        return original_output + lora_output

    def get_merged_weight(self) -> np.ndarray:
        """Merge LoRA weights into the original -- for inference."""
        return self.W_frozen + (self.B @ self.A) * self.scaling

    def trainable_params(self) -> int:
        """Count only the trainable parameters (B and A)."""
        return self.B.size + self.A.size

    def total_params(self) -> int:
        """Count all parameters including frozen."""
        return self.W_frozen.size + self.B.size + self.A.size

    def compression_ratio(self) -> float:
        """How much smaller are trainable params vs full?"""
        return self.trainable_params() / self.W_frozen.size * 100


def demonstrate_lora_mechanics():
    """Show LoRA in action with concrete numbers."""
    print("=" * 70)
    print("PART 2: LoRA From Scratch -- The Mechanics")
    print("=" * 70)

    d = 64  # scaled down from 4096

    print(f"\n  Simulating a transformer attention layer (d={d}):")
    print()

    # Show different rank configurations
    print(f"  {'Rank':<8} {'Trainable':<15} {'Total':<15} {'% Trainable':<15} {'Compression'}")
    print(f"  {'-'*8} {'-'*15} {'-'*15} {'-'*15} {'-'*12}")

    for rank in [1, 2, 4, 8, 16, 32]:
        lora = LoRALayer(d, d, rank=rank)
        trainable = lora.trainable_params()
        total = lora.total_params()
        pct = lora.compression_ratio()
        compression = d * d / trainable

        print(f"  r={rank:<5} {trainable:<15,} {total:<15,} {pct:<15.2f}% {compression:.0f}x")

    # Demonstrate the forward pass
    print(f"\n  --- Forward Pass Demo (rank=8) ---\n")
    lora = LoRALayer(d, d, rank=8)
    x = np.random.randn(1, d).astype(np.float32)  # single input

    # Before any training (B is zeros)
    output_before = lora.forward(x)
    original_only = x @ lora.W_frozen
    diff_before = np.linalg.norm(output_before - original_only)
    print(f"  Before training (B=zeros):")
    print(f"    LoRA output == Original output? Diff = {diff_before:.10f}")
    print(f"    (Should be ~0 because B is initialized to zeros)")

    # Simulate training: B gets updated
    lora.B = np.random.randn(d, 8).astype(np.float32) * 0.01
    output_after = lora.forward(x)
    diff_after = np.linalg.norm(output_after - original_only)
    print(f"\n  After training (B has learned values):")
    print(f"    LoRA output vs Original output: Diff = {diff_after:.6f}")
    print(f"    The LoRA adapter has modified the behavior!")

    # Show merging
    W_merged = lora.get_merged_weight()
    output_merged = x @ W_merged
    merge_diff = np.linalg.norm(output_after - output_merged)
    print(f"\n  Merged weight (W + B@A*scaling):")
    print(f"    Merged output vs LoRA output: Diff = {merge_diff:.10f}")
    print(f"    (Should be ~0: merging is mathematically exact)")

    print("""
  KEY INSIGHT: At inference time, you can merge the LoRA weights
  back into the original model. The result is a single weight matrix
  with ZERO additional latency. LoRA is free at inference!
""")


# ── Scaling to Real Models ───────────────────────────────────────────

def demonstrate_real_scale():
    """Show what LoRA looks like at real model scale."""
    print("=" * 70)
    print("PART 3: LoRA at Real Scale")
    print("=" * 70)

    configs = [
        {"name": "LLaMA-2 7B",  "hidden": 4096, "layers": 32, "target_modules": 4},
        {"name": "LLaMA-2 13B", "hidden": 5120, "layers": 40, "target_modules": 4},
        {"name": "LLaMA-2 70B", "hidden": 8192, "layers": 80, "target_modules": 4},
        {"name": "Mistral 7B",  "hidden": 4096, "layers": 32, "target_modules": 4},
    ]

    print(f"\n  Applying LoRA to Q, K, V, O projections in every layer:")
    print(f"\n  {'Model':<18} {'Rank':<6} {'LoRA Params':<15} {'Total Params':<15} {'% Trainable':<12} {'Memory Saved'}")
    print(f"  {'-'*18} {'-'*6} {'-'*15} {'-'*15} {'-'*12} {'-'*12}")

    for config in configs:
        d = config["hidden"]
        n_layers = config["layers"]
        n_modules = config["target_modules"]  # Q, K, V, O

        for rank in [4, 8, 16, 32]:
            # LoRA params per module: B(d,r) + A(r,d) = 2*d*r
            lora_per_module = 2 * d * rank
            total_lora = lora_per_module * n_modules * n_layers

            # Full params for those modules
            full_per_module = d * d
            total_full = full_per_module * n_modules * n_layers

            pct = total_lora / total_full * 100

            # Memory: LoRA params in fp32 (trainable) vs full model
            lora_mem_mb = total_lora * 4 / (1024**2)
            full_mem_mb = total_full * 4 / (1024**2)
            saved_pct = (1 - lora_mem_mb / full_mem_mb) * 100

            if rank == 8:  # Only show rank=8 to keep table clean
                print(f"  {config['name']:<18} r={rank:<3} {total_lora:<15,} {total_full:<15,} {pct:<12.2f}% {saved_pct:.1f}%")

    # Show the alpha/rank scaling
    print(f"\n  --- Alpha and Rank Scaling ---\n")
    print(f"  The scaling factor alpha/r controls how much LoRA changes the output.")
    print(f"  Common settings and their effect:\n")
    print(f"  {'alpha':<8} {'rank':<8} {'scaling':<10} {'Interpretation'}")
    print(f"  {'-'*8} {'-'*8} {'-'*10} {'-'*40}")

    settings = [
        (8, 8, "Conservative -- small changes"),
        (16, 8, "Standard -- balanced"),
        (32, 8, "Aggressive -- larger changes"),
        (16, 4, "High scaling -- bigger per-rank impact"),
        (16, 16, "Low scaling -- subtle per-rank impact"),
        (32, 16, "Standard -- balanced at higher rank"),
    ]

    for alpha, rank, note in settings:
        scaling = alpha / rank
        print(f"  {alpha:<8} {rank:<8} {scaling:<10.2f} {note}")

    print("""
  RULE OF THUMB:
  - Start with rank=8, alpha=16 (scaling=2.0)
  - If underfitting: increase rank or alpha
  - If overfitting: decrease rank or alpha
  - Target modules: at minimum Q and V projections
  - More modules = more expressiveness but more memory
""")


# ── Multiple LoRA Adapters ───────────────────────────────────────────

def demonstrate_lora_swapping():
    """Show how multiple LoRA adapters can be swapped on one base model."""
    print("=" * 70)
    print("PART 4: LoRA Adapter Swapping")
    print("=" * 70)

    d = 32
    np.random.seed(42)

    # One base model, three different LoRA adapters
    base_W = np.random.randn(d, d).astype(np.float32) * 0.02

    adapters = {
        "Medical QA": {"B": np.random.randn(d, 4) * 0.01, "A": np.random.randn(4, d) * 0.01},
        "Legal Summary": {"B": np.random.randn(d, 4) * 0.02, "A": np.random.randn(4, d) * 0.01},
        "Code Review": {"B": np.random.randn(d, 4) * 0.005, "A": np.random.randn(4, d) * 0.015},
    }

    x = np.random.randn(1, d).astype(np.float32)
    base_output = x @ base_W

    print(f"\n  Base model output norm: {np.linalg.norm(base_output):.4f}")
    print(f"\n  Swapping adapters on the SAME base model:\n")

    adapter_sizes = {}
    for name, adapter in adapters.items():
        B, A = adapter["B"].astype(np.float32), adapter["A"].astype(np.float32)
        W_merged = base_W + (B @ A) * 2.0  # alpha/r = 2.0
        adapted_output = x @ W_merged
        delta = np.linalg.norm(adapted_output - base_output)
        adapter_size = (B.size + A.size) * 4  # bytes

        print(f"  [{name}]")
        print(f"    Adapter size: {adapter_size:,} bytes ({adapter_size/1024:.1f} KB)")
        print(f"    Output delta from base: {delta:.4f}")
        print(f"    Swap time: instant (just load B and A)")
        print()
        adapter_sizes[name] = adapter_size

    print(f"  Compare to full model weight: {base_W.size * 4:,} bytes ({base_W.size * 4 / 1024:.1f} KB)")
    print(f"  Each adapter is {list(adapter_sizes.values())[0] / (base_W.size * 4) * 100:.1f}% of full weight size")
    print("""
  THE POWER OF LoRA:
  - One base model serves multiple tasks
  - Each adapter is tiny (megabytes, not gigabytes)
  - Swap adapters in milliseconds
  - No need to store multiple full model copies
  - Deploy one model, many behaviors
""")


# ── Main ─────────────────────────────────────────────────────────────

def main():
    """Run all LoRA demonstrations."""
    print("=" * 70)
    print("LoRA: Low-Rank Adaptation of Large Language Models")
    print("=" * 70)
    print()
    print("  The paper: https://arxiv.org/abs/2106.09685")
    print("  The insight: Fine-tuning changes live in a low-rank subspace")
    print("  The trick: Learn W_new = W_frozen + B @ A where rank(BA) << dim(W)")
    print()

    demonstrate_low_rank_approximation()
    demonstrate_lora_mechanics()
    demonstrate_real_scale()
    demonstrate_lora_swapping()

    # Save results
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    summary = {
        "lora_key_facts": {
            "typical_rank": "4-32",
            "typical_alpha": "16-32",
            "parameter_reduction": "99%+",
            "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
            "inference_overhead": "zero (weights merge)",
            "adapter_size_7b_r8": "~20 MB vs ~14 GB full model",
        },
        "rank_comparison_64d": {},
    }

    for rank in [1, 2, 4, 8, 16, 32]:
        trainable = 2 * 64 * rank
        full = 64 * 64
        summary["rank_comparison_64d"][f"r={rank}"] = {
            "trainable_params": trainable,
            "full_params": full,
            "compression_ratio": f"{full/trainable:.0f}x",
        }

    with open(results_dir / "lora_mechanics.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {results_dir / 'lora_mechanics.json'}")
    print("\n--> Next: Run quantization_basics.py to see how quantization complements LoRA.")


if __name__ == "__main__":
    main()
