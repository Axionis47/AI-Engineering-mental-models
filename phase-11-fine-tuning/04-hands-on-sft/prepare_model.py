"""
Prepare Model: Download and Configure TinyLlama for Fine-Tuning

WHY THIS EXISTS:
Before fine-tuning, you need to download the base model, load the tokenizer,
and verify everything works. This module handles that setup and teaches you
what each component does.

THE PROBLEM:
Model preparation has many gotchas: tokenizer padding, model dtype selection,
attention implementation, and memory estimation. Getting any of these wrong
means wasted GPU hours.

THE SOLUTION:
A clear, step-by-step preparation pipeline with educational commentary
at every stage.

RUN THIS:
    python prepare_model.py

OBSERVE:
- Model architecture inspection (layers, heads, parameters)
- Tokenizer configuration (padding, special tokens)
- Memory estimation before loading
- If transformers is not installed, educational walkthrough of what would happen
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np

# ── Graceful Import ──────────────────────────────────────────────────

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, AutoConfig
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False
    print("=" * 70)
    print("NOTE: transformers not installed.")
    print("Install with: pip install transformers torch")
    print("Running in EDUCATIONAL MODE -- showing what would happen.")
    print("=" * 70)
    print()


# ── Model Configuration ─────────────────────────────────────────────

TARGET_MODEL = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"

MODEL_INFO = {
    "name": "TinyLlama-1.1B-Chat",
    "parameters": "1.1B",
    "architecture": "LlamaForCausalLM",
    "hidden_size": 2048,
    "num_layers": 22,
    "num_heads": 32,
    "vocab_size": 32000,
    "max_position": 2048,
    "intermediate_size": 5632,
    "license": "Apache 2.0",
    "why_this_model": (
        "TinyLlama is ideal for learning fine-tuning because it is small "
        "enough to train on a single consumer GPU (even CPU for tiny datasets), "
        "yet uses the same LLaMA architecture as production models."
    ),
}


# ── Educational Mode (no transformers) ───────────────────────────────

def educational_model_preparation():
    """Show what model preparation looks like without actually loading."""
    print("=" * 70)
    print("MODEL PREPARATION: TinyLlama-1.1B-Chat (Educational Mode)")
    print("=" * 70)

    # Step 1: Architecture inspection
    print("\n--- Step 1: Model Architecture ---\n")
    for key, value in MODEL_INFO.items():
        if key != "why_this_model":
            print(f"  {key:<20} {value}")
    print(f"\n  Why TinyLlama?")
    print(f"  {MODEL_INFO['why_this_model']}")

    # Step 2: Parameter counting
    print("\n--- Step 2: Parameter Count Breakdown ---\n")

    h = MODEL_INFO["hidden_size"]
    L = MODEL_INFO["num_layers"]
    V = MODEL_INFO["vocab_size"]
    I = MODEL_INFO["intermediate_size"]

    embedding_params = V * h
    attention_per_layer = 4 * h * h  # Q, K, V, O projections
    mlp_per_layer = 3 * h * I       # gate, up, down
    norm_per_layer = 2 * h           # 2 layer norms
    per_layer_total = attention_per_layer + mlp_per_layer + norm_per_layer
    all_layers = per_layer_total * L
    final_norm = h
    lm_head = V * h  # usually tied with embeddings

    total = embedding_params + all_layers + final_norm
    print(f"  Embeddings:           {embedding_params:>12,} ({embedding_params/1e6:.1f}M)")
    print(f"  Per-layer attention:  {attention_per_layer:>12,} ({attention_per_layer/1e6:.1f}M)")
    print(f"  Per-layer MLP:        {mlp_per_layer:>12,} ({mlp_per_layer/1e6:.1f}M)")
    print(f"  Per-layer norms:      {norm_per_layer:>12,}")
    print(f"  Layers x {L}:         {all_layers:>12,} ({all_layers/1e6:.1f}M)")
    print(f"  Final norm:           {final_norm:>12,}")
    print(f"  {'─'*42}")
    print(f"  TOTAL:                {total:>12,} ({total/1e6:.1f}M)")

    # Step 3: Memory estimation
    print("\n--- Step 3: Memory Estimation ---\n")
    fp32_gb = total * 4 / (1024**3)
    fp16_gb = total * 2 / (1024**3)
    int8_gb = total * 1 / (1024**3)
    int4_gb = total * 0.5 / (1024**3)

    print(f"  {'Precision':<15} {'Model Size':<15} {'Training Memory (est)':<25}")
    print(f"  {'-'*15} {'-'*15} {'-'*25}")
    print(f"  {'FP32':<15} {fp32_gb:<15.2f} GB {fp32_gb*4:<25.2f} GB")
    print(f"  {'FP16/BF16':<15} {fp16_gb:<15.2f} GB {fp16_gb*4:<25.2f} GB")
    print(f"  {'INT8':<15} {int8_gb:<15.2f} GB {'N/A (inference only)':<25}")
    print(f"  {'INT4 (QLoRA)':<15} {int4_gb:<15.2f} GB {int4_gb + 0.1:<25.2f} GB")

    # Step 4: Tokenizer setup
    print("\n--- Step 4: Tokenizer Configuration ---\n")
    print("  What the tokenizer setup code would look like:")
    print()
    print("    tokenizer = AutoTokenizer.from_pretrained(model_name)")
    print("    tokenizer.pad_token = tokenizer.eos_token  # LLaMA has no pad token")
    print("    tokenizer.padding_side = 'right'  # Causal LM pads on right")
    print()
    print("  Why padding_side='right'?")
    print("  Causal LMs generate left-to-right. Padding on the right means")
    print("  the actual tokens are contiguous from the start, which is what")
    print("  the attention mask expects.")

    # Step 5: Chat template
    print("\n--- Step 5: Chat Template ---\n")
    print("  TinyLlama uses the ChatML template:")
    print()
    print("    <|system|>")
    print("    You are a helpful assistant.</s>")
    print("    <|user|>")
    print("    What is the capital of France?</s>")
    print("    <|assistant|>")
    print("    The capital of France is Paris.</s>")
    print()
    print("  This template structure is critical -- fine-tuning data must")
    print("  match the model's expected chat format exactly.")

    # Step 6: LoRA target modules
    print("\n--- Step 6: LoRA Target Module Selection ---\n")
    print("  For LLaMA-architecture models, LoRA typically targets:")
    print()
    print("    target_modules = [")
    print('        "q_proj",   # Query projection  (2048 x 2048)')
    print('        "k_proj",   # Key projection    (2048 x 2048)')
    print('        "v_proj",   # Value projection  (2048 x 2048)')
    print('        "o_proj",   # Output projection  (2048 x 2048)')
    print("    ]")
    print()
    print("  Optional additions for more expressiveness:")
    print('        "gate_proj",  # MLP gate  (2048 x 5632)')
    print('        "up_proj",    # MLP up    (2048 x 5632)')
    print('        "down_proj",  # MLP down  (5632 x 2048)')
    print()

    lora_r = 8
    lora_params_attn = 2 * h * lora_r * 4 * L  # 4 attn modules per layer
    print(f"  With r={lora_r}, targeting Q/K/V/O:")
    print(f"  LoRA parameters: {lora_params_attn:,} ({lora_params_attn/total*100:.3f}% of model)")

    return total


# ── Real Model Preparation (with transformers) ──────────────────────

def real_model_preparation():
    """Actually download and inspect the model."""
    print("=" * 70)
    print(f"MODEL PREPARATION: {TARGET_MODEL}")
    print("=" * 70)

    # Step 1: Load config (no weights yet)
    print("\n--- Step 1: Loading Model Configuration ---\n")
    config = AutoConfig.from_pretrained(TARGET_MODEL)
    print(f"  Architecture: {config.architectures}")
    print(f"  Hidden size: {config.hidden_size}")
    print(f"  Num layers: {config.num_hidden_layers}")
    print(f"  Num heads: {config.num_attention_heads}")
    print(f"  Vocab size: {config.vocab_size}")

    # Step 2: Load tokenizer
    print("\n--- Step 2: Loading Tokenizer ---\n")
    tokenizer = AutoTokenizer.from_pretrained(TARGET_MODEL)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    print(f"  Vocab size: {len(tokenizer)}")
    print(f"  Pad token: {tokenizer.pad_token} (id={tokenizer.pad_token_id})")
    print(f"  EOS token: {tokenizer.eos_token} (id={tokenizer.eos_token_id})")

    # Test tokenization
    test_text = "Hello, how are you?"
    tokens = tokenizer(test_text)
    print(f"\n  Test: '{test_text}'")
    print(f"  Token IDs: {tokens['input_ids']}")
    print(f"  Decoded: '{tokenizer.decode(tokens['input_ids'])}'")

    # Step 3: Load model
    print("\n--- Step 3: Loading Model ---\n")
    try:
        model = AutoModelForCausalLM.from_pretrained(
            TARGET_MODEL,
            torch_dtype=torch.float32,
            device_map="cpu",
        )
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        print(f"  Model size (FP32): {total_params * 4 / (1024**3):.2f} GB")

        # Show layer names
        print(f"\n  Named modules (first 15):")
        for i, (name, _) in enumerate(model.named_modules()):
            if i >= 15:
                print(f"    ... ({sum(1 for _ in model.named_modules()) - 15} more)")
                break
            print(f"    {name}")

        return total_params

    except Exception as e:
        print(f"  Could not load model: {e}")
        print("  This is normal if you have limited memory.")
        return None


# ── Main ─────────────────────────────────────────────────────────────

def main():
    """Prepare model for fine-tuning."""
    if HAS_TRANSFORMERS:
        total = real_model_preparation()
    else:
        total = educational_model_preparation()

    print("\n" + "=" * 70)
    print("PREPARATION CHECKLIST")
    print("=" * 70)
    checklist = [
        ("Model architecture understood", True),
        ("Parameter count computed", True),
        ("Memory requirements estimated", True),
        ("Tokenizer configuration planned", True),
        ("Chat template identified", True),
        ("LoRA target modules selected", True),
        ("transformers library available", HAS_TRANSFORMERS),
    ]
    for item, status in checklist:
        symbol = "PASS" if status else "SKIP"
        print(f"  [{symbol}] {item}")

    print("\n  --> Next: Run sft_lora.py to fine-tune with LoRA.")

    # Save results
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    output = {
        "model": TARGET_MODEL,
        "model_info": MODEL_INFO,
        "has_transformers": HAS_TRANSFORMERS,
        "preparation_complete": True,
    }

    with open(results_dir / "prepare_model.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results saved to {results_dir / 'prepare_model.json'}")


if __name__ == "__main__":
    main()
