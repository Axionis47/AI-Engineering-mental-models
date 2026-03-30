"""
Supervised Fine-Tuning with LoRA: The Complete Pipeline

WHY THIS EXISTS:
This is the hands-on module where fine-tuning actually happens. We take
TinyLlama, apply LoRA adapters, and train it on a custom dataset. If the
required libraries are not installed, we walk through every step with
educational commentary and simulated output.

THE PROBLEM:
You have a base model and a dataset. How do you actually wire up LoRA,
configure the trainer, and run fine-tuning without burning GPU hours
on mistakes?

THE SOLUTION:
A complete SFT pipeline with PEFT (LoRA) and TRL (SFTTrainer), plus
a detailed fallback mode that teaches the concepts even without a GPU.

RUN THIS:
    python sft_lora.py

OBSERVE:
- LoRA configuration and what each parameter means
- Training dataset formatting (instruction/input/output to chat)
- Training loop with loss tracking
- If no GPU/libraries: simulated training with educational commentary
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

import numpy as np

# ── Graceful Imports ─────────────────────────────────────────────────

HAS_TRANSFORMERS = False
HAS_PEFT = False
HAS_TRL = False

try:
    from transformers import AutoModelForCausalLM, AutoTokenizer, TrainingArguments
    import torch
    HAS_TRANSFORMERS = True
except ImportError:
    pass

try:
    from peft import LoraConfig, get_peft_model, TaskType
    HAS_PEFT = True
except ImportError:
    pass

try:
    from trl import SFTTrainer
    HAS_TRL = True
except ImportError:
    pass

if not all([HAS_TRANSFORMERS, HAS_PEFT, HAS_TRL]):
    missing = []
    if not HAS_TRANSFORMERS:
        missing.append("transformers + torch")
    if not HAS_PEFT:
        missing.append("peft")
    if not HAS_TRL:
        missing.append("trl")
    print("=" * 70)
    print(f"NOTE: Missing packages: {', '.join(missing)}")
    print("Install with: pip install transformers peft trl torch")
    print("Running in EDUCATIONAL MODE -- showing what would happen.")
    print("=" * 70)
    print()


# ── Training Dataset ─────────────────────────────────────────────────

TRAINING_DATA = [
    {
        "instruction": "Extract the key entities from the following text.",
        "input": "Apple Inc. announced today that CEO Tim Cook will present the new iPhone 16 at the Cupertino headquarters on September 9, 2024.",
        "output": "Entities: Apple Inc. (Organization), Tim Cook (Person), iPhone 16 (Product), Cupertino (Location), September 9, 2024 (Date)",
    },
    {
        "instruction": "Extract the key entities from the following text.",
        "input": "The European Central Bank raised interest rates by 0.25% following the Frankfurt meeting chaired by Christine Lagarde.",
        "output": "Entities: European Central Bank (Organization), 0.25% (Quantity), Frankfurt (Location), Christine Lagarde (Person)",
    },
    {
        "instruction": "Extract the key entities from the following text.",
        "input": "Tesla delivered 435,000 vehicles in Q3 2024, with the Model Y being the top seller in China and Europe.",
        "output": "Entities: Tesla (Organization), 435,000 (Quantity), Q3 2024 (Date), Model Y (Product), China (Location), Europe (Location)",
    },
    {
        "instruction": "Extract the key entities from the following text.",
        "input": "Dr. Sarah Chen published her findings on CRISPR gene editing in Nature Medicine, funded by the NIH grant program.",
        "output": "Entities: Dr. Sarah Chen (Person), CRISPR (Technology), Nature Medicine (Publication), NIH (Organization)",
    },
    {
        "instruction": "Extract the key entities from the following text.",
        "input": "Microsoft acquired Activision Blizzard for $68.7 billion, pending regulatory approval from the FTC.",
        "output": "Entities: Microsoft (Organization), Activision Blizzard (Organization), $68.7 billion (Monetary), FTC (Organization)",
    },
    {
        "instruction": "Classify the sentiment of the following customer review.",
        "input": "The product arrived on time and works exactly as described. Great value for the price.",
        "output": "Sentiment: positive. Reasoning: On-time delivery, meets expectations, good value.",
    },
    {
        "instruction": "Classify the sentiment of the following customer review.",
        "input": "Terrible quality. The screen cracked after two days and customer support was unhelpful.",
        "output": "Sentiment: negative. Reasoning: Quality failure, poor durability, bad support experience.",
    },
    {
        "instruction": "Classify the sentiment of the following customer review.",
        "input": "It is okay for the price point. Nothing special but gets the job done.",
        "output": "Sentiment: neutral. Reasoning: Meets basic expectations, no strong positive or negative signals.",
    },
    {
        "instruction": "Summarize the following paragraph in one sentence.",
        "input": "Machine learning models require large amounts of training data to achieve good performance. The quality of this data is often more important than the quantity. Noisy, mislabeled, or biased data can lead to models that perform well on benchmarks but fail in production.",
        "output": "Data quality matters more than quantity for ML model performance, as poor data leads to production failures despite good benchmark scores.",
    },
    {
        "instruction": "Summarize the following paragraph in one sentence.",
        "input": "The transformer architecture, introduced in the 2017 paper Attention Is All You Need, replaced recurrent neural networks as the dominant architecture for NLP. Its key innovation was the self-attention mechanism, which allows the model to weigh the importance of different parts of the input when producing each part of the output.",
        "output": "The transformer architecture revolutionized NLP by introducing self-attention, replacing RNNs as the dominant approach since 2017.",
    },
]


def format_for_chat(example: dict) -> str:
    """Convert instruction/input/output format to ChatML chat template."""
    return (
        f"<|system|>\nYou are a helpful assistant that follows instructions precisely.</s>\n"
        f"<|user|>\n{example['instruction']}\n\nInput: {example['input']}</s>\n"
        f"<|assistant|>\n{example['output']}</s>"
    )


# ── LoRA Configuration ──────────────────────────────────────────────

LORA_CONFIG = {
    "r": 8,                          # Rank of the low-rank matrices
    "lora_alpha": 16,                # Scaling factor (alpha/r = 2.0)
    "target_modules": [
        "q_proj", "k_proj",          # Attention queries and keys
        "v_proj", "o_proj",          # Attention values and output
    ],
    "lora_dropout": 0.05,            # Regularization
    "bias": "none",                  # Do not train bias terms
    "task_type": "CAUSAL_LM",        # Causal language modeling
}

TRAINING_CONFIG = {
    "output_dir": "./sft_output",
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 4,
    "learning_rate": 2e-4,
    "weight_decay": 0.01,
    "warmup_ratio": 0.1,
    "lr_scheduler_type": "cosine",
    "logging_steps": 1,
    "save_strategy": "epoch",
    "fp16": False,
    "bf16": False,
    "max_seq_length": 512,
}


# ── Educational Mode ─────────────────────────────────────────────────

def educational_sft():
    """Walk through the entire SFT pipeline with explanations."""
    print("=" * 70)
    print("SUPERVISED FINE-TUNING WITH LoRA (Educational Mode)")
    print("=" * 70)

    # Step 1: Dataset preparation
    print("\n--- Step 1: Dataset Preparation ---\n")
    print(f"  Training examples: {len(TRAINING_DATA)}")
    print(f"  Tasks: entity extraction, sentiment classification, summarization")
    print(f"\n  Sample formatted example:")
    sample = format_for_chat(TRAINING_DATA[0])
    for line in sample.split("\n"):
        print(f"    {line}")

    # Step 2: LoRA configuration
    print(f"\n--- Step 2: LoRA Configuration ---\n")
    for key, value in LORA_CONFIG.items():
        explanation = {
            "r": "Rank of decomposition. Higher = more expressive, more memory",
            "lora_alpha": f"Scaling = alpha/r = {LORA_CONFIG['lora_alpha']}/{LORA_CONFIG['r']} = {LORA_CONFIG['lora_alpha']/LORA_CONFIG['r']}",
            "target_modules": "Which weight matrices get LoRA adapters",
            "lora_dropout": "Dropout on LoRA path for regularization",
            "bias": "Whether to train bias terms (usually no)",
            "task_type": "Tells PEFT this is autoregressive generation",
        }.get(key, "")
        print(f"  {key:<20} = {str(value):<30} # {explanation}")

    # Step 3: Parameter count
    print(f"\n--- Step 3: Parameter Analysis ---\n")
    h = 2048  # TinyLlama hidden size
    r = LORA_CONFIG["r"]
    n_modules = len(LORA_CONFIG["target_modules"])
    n_layers = 22

    lora_per_module = 2 * h * r
    total_lora = lora_per_module * n_modules * n_layers
    total_model = 1_100_000_000  # 1.1B

    print(f"  Base model parameters: {total_model:,}")
    print(f"  LoRA parameters per module: {lora_per_module:,}")
    print(f"  Total LoRA parameters: {total_lora:,}")
    print(f"  Percentage trainable: {total_lora/total_model*100:.4f}%")
    print(f"  Compression ratio: {total_model/total_lora:.0f}x")

    # Step 4: Training configuration
    print(f"\n--- Step 4: Training Configuration ---\n")
    for key, value in TRAINING_CONFIG.items():
        print(f"  {key:<35} = {value}")

    effective_batch = TRAINING_CONFIG["per_device_train_batch_size"] * TRAINING_CONFIG["gradient_accumulation_steps"]
    steps_per_epoch = max(1, len(TRAINING_DATA) // effective_batch)
    total_steps = steps_per_epoch * TRAINING_CONFIG["num_train_epochs"]
    print(f"\n  Effective batch size: {effective_batch}")
    print(f"  Steps per epoch: {steps_per_epoch}")
    print(f"  Total training steps: {total_steps}")

    # Step 5: Simulated training
    print(f"\n--- Step 5: Simulated Training ---\n")
    np.random.seed(42)
    losses = []
    print(f"  {'Step':<8} {'Epoch':<8} {'Loss':<12} {'LR':<15} {'Status'}")
    print(f"  {'-'*8} {'-'*8} {'-'*12} {'-'*15} {'-'*20}")

    for step in range(1, total_steps + 1):
        epoch = (step - 1) // steps_per_epoch + 1
        # Simulate decreasing loss with some noise
        base_loss = 2.5 * np.exp(-0.15 * step) + 0.3
        noise = np.random.normal(0, 0.05)
        loss = max(0.1, base_loss + noise)
        losses.append(loss)

        # Cosine LR schedule
        progress = step / total_steps
        warmup_ratio = TRAINING_CONFIG["warmup_ratio"]
        if progress < warmup_ratio:
            lr = TRAINING_CONFIG["learning_rate"] * (progress / warmup_ratio)
        else:
            lr = TRAINING_CONFIG["learning_rate"] * 0.5 * (1 + np.cos(np.pi * (progress - warmup_ratio) / (1 - warmup_ratio)))

        status = ""
        if step == 1:
            status = "Training started"
        elif step == steps_per_epoch:
            status = "End of epoch 1"
        elif step == 2 * steps_per_epoch:
            status = "End of epoch 2"
        elif step == total_steps:
            status = "Training complete!"

        print(f"  {step:<8} {epoch:<8} {loss:<12.4f} {lr:<15.6f} {status}")

    print(f"\n  Final loss: {losses[-1]:.4f}")
    print(f"  Best loss:  {min(losses):.4f}")
    print(f"  Loss reduction: {(losses[0] - losses[-1]) / losses[0] * 100:.1f}%")

    # Step 6: What the code would look like
    print(f"\n--- Step 6: The Actual Code (for reference) ---\n")
    print("""    from transformers import AutoModelForCausalLM, AutoTokenizer
    from peft import LoraConfig, get_peft_model
    from trl import SFTTrainer, SFTConfig

    # Load model and tokenizer
    model = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    tokenizer = AutoTokenizer.from_pretrained("TinyLlama/TinyLlama-1.1B-Chat-v1.0")

    # Apply LoRA
    lora_config = LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj","v_proj"])
    model = get_peft_model(model, lora_config)

    # Train
    trainer = SFTTrainer(model=model, tokenizer=tokenizer, train_dataset=dataset,
                         args=SFTConfig(output_dir="./output", num_train_epochs=3))
    trainer.train()

    # Save LoRA adapter (not the full model!)
    model.save_pretrained("./lora_adapter")
""")

    return losses


# ── Real Training Mode ───────────────────────────────────────────────

def real_sft():
    """Actually run SFT with LoRA if all dependencies are available."""
    print("=" * 70)
    print("SUPERVISED FINE-TUNING WITH LoRA (Real Mode)")
    print("=" * 70)

    print("\n  Loading model and tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        trust_remote_code=True,
    )
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model = AutoModelForCausalLM.from_pretrained(
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        torch_dtype=torch.float32,
        device_map="cpu",
    )

    print(f"  Model loaded: {sum(p.numel() for p in model.parameters()):,} parameters")

    # Apply LoRA
    print("\n  Applying LoRA configuration...")
    lora_config = LoraConfig(
        r=LORA_CONFIG["r"],
        lora_alpha=LORA_CONFIG["lora_alpha"],
        target_modules=LORA_CONFIG["target_modules"],
        lora_dropout=LORA_CONFIG["lora_dropout"],
        bias=LORA_CONFIG["bias"],
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    # Format dataset
    formatted_data = [{"text": format_for_chat(ex)} for ex in TRAINING_DATA]

    from datasets import Dataset
    train_dataset = Dataset.from_list(formatted_data)

    # Training arguments
    output_dir = Path(__file__).parent / "sft_output"
    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=TRAINING_CONFIG["num_train_epochs"],
        per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        warmup_ratio=TRAINING_CONFIG["warmup_ratio"],
        lr_scheduler_type=TRAINING_CONFIG["lr_scheduler_type"],
        logging_steps=TRAINING_CONFIG["logging_steps"],
        save_strategy=TRAINING_CONFIG["save_strategy"],
        report_to="none",
    )

    # Train
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=train_dataset,
        args=training_args,
        max_seq_length=TRAINING_CONFIG["max_seq_length"],
    )

    print("\n  Starting training...")
    result = trainer.train()
    print(f"\n  Training complete!")
    print(f"  Final loss: {result.training_loss:.4f}")

    # Save adapter
    adapter_dir = Path(__file__).parent / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"  LoRA adapter saved to: {adapter_dir}")

    return [result.training_loss]


# ── Main ─────────────────────────────────────────────────────────────

def main():
    """Run SFT pipeline."""
    can_train = all([HAS_TRANSFORMERS, HAS_PEFT, HAS_TRL])

    if can_train:
        try:
            losses = real_sft()
        except Exception as e:
            print(f"\n  Real training failed: {e}")
            print("  Falling back to educational mode.\n")
            losses = educational_sft()
    else:
        losses = educational_sft()

    # Save results
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    output = {
        "mode": "real" if can_train else "educational",
        "lora_config": LORA_CONFIG,
        "training_config": TRAINING_CONFIG,
        "dataset_size": len(TRAINING_DATA),
        "final_loss": float(losses[-1]) if losses else None,
    }

    with open(results_dir / "sft_training.json", "w") as f:
        json.dump(output, f, indent=2)

    print(f"\n  Results saved to {results_dir / 'sft_training.json'}")
    print("\n  --> Next: Run merge_and_test.py to merge and test the adapter.")


if __name__ == "__main__":
    main()
