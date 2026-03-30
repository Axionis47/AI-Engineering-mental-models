"""
Synthetic Data Generation: Scale from 5 Examples to 50

WHY THIS EXISTS:
You have 5 perfect examples but need 50+ for fine-tuning. Manually
writing examples is slow and expensive. This module uses an LLM to
generate high-quality synthetic training data from your seed examples.

THE SOLUTION:
1. Start with 5 hand-crafted seed examples
2. Use the LLM to generate variations
3. Validate the generated examples
4. Filter out low-quality ones
5. End up with 50 usable training examples

RUN THIS:
    python synthetic_data.py

OBSERVE:
- The LLM generates diverse variations from seed examples
- Not all generated examples are good -- validation is crucial
- Quality vs quantity tradeoff is visible in the output
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient


# ── Seed Examples ─────────────────────────────────────────────────────

SEED_EXAMPLES = [
    {
        "instruction": "Classify the customer support ticket priority as low, medium, or high.",
        "input": "My account password is not working and I cannot log in to access my files.",
        "output": "high",
    },
    {
        "instruction": "Classify the customer support ticket priority as low, medium, or high.",
        "input": "Can you change the color theme of my dashboard to dark mode?",
        "output": "low",
    },
    {
        "instruction": "Classify the customer support ticket priority as low, medium, or high.",
        "input": "The payment processing is failing for all customers in the EU region.",
        "output": "high",
    },
    {
        "instruction": "Classify the customer support ticket priority as low, medium, or high.",
        "input": "I would like to update my billing address for next month's invoice.",
        "output": "medium",
    },
    {
        "instruction": "Classify the customer support ticket priority as low, medium, or high.",
        "input": "The export to CSV feature sometimes misses the last row of data.",
        "output": "medium",
    },
]


def generate_synthetic_examples(
    client: OllamaClient,
    seeds: list,
    num_to_generate: int = 10,
) -> list:
    """
    Use an LLM to generate new training examples based on seed examples.
    """
    # Format seeds for the prompt
    seed_text = ""
    for i, s in enumerate(seeds, 1):
        seed_text += f"\nExample {i}:\n"
        seed_text += f"  Input: {s['input']}\n"
        seed_text += f"  Output: {s['output']}\n"

    prompt = f"""You are a dataset generation assistant. Given these example customer support ticket classifications, generate {num_to_generate} NEW and DIVERSE examples.

TASK: Classify customer support ticket priority as low, medium, or high.

EXISTING EXAMPLES:{seed_text}

RULES:
1. Each example must be a realistic customer support ticket
2. Output must be exactly one of: low, medium, high
3. Vary the topics: billing, technical, account, feature requests, bugs
4. Vary the urgency levels proportionally (roughly 30% low, 40% medium, 30% high)
5. Make tickets sound like real customers -- varied writing styles

Generate exactly {num_to_generate} new examples. Format each as:
INPUT: <the ticket text>
OUTPUT: <low/medium/high>

Generate now:"""

    response = client.messages.create(
        model="llama3.2",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}],
    )

    return parse_generated_examples(response.content[0].text, seeds[0]["instruction"])


def parse_generated_examples(raw_text: str, instruction: str) -> list:
    """
    Parse the LLM's generated examples into structured format.
    Handles various output formats gracefully.
    """
    examples = []
    lines = raw_text.strip().split("\n")

    current_input = None
    for line in lines:
        line = line.strip()
        if not line:
            continue

        # Look for INPUT: pattern
        if line.upper().startswith("INPUT:"):
            current_input = line[6:].strip()
        elif line.upper().startswith("OUTPUT:") and current_input:
            output = line[7:].strip().lower()
            # Validate output is one of our expected labels
            if output in ("low", "medium", "high"):
                examples.append({
                    "instruction": instruction,
                    "input": current_input,
                    "output": output,
                })
            current_input = None

    return examples


def validate_synthetic_examples(
    synthetic: list,
    seeds: list,
) -> dict:
    """
    Validate synthetic examples for quality.
    """
    valid = []
    rejected = []

    seed_inputs = {s["input"].lower().strip() for s in seeds}

    for ex in synthetic:
        issues = []

        # Check: not a copy of a seed
        if ex["input"].lower().strip() in seed_inputs:
            issues.append("duplicate_of_seed")

        # Check: minimum input length
        if len(ex["input"].split()) < 5:
            issues.append("too_short")

        # Check: valid output
        if ex["output"] not in ("low", "medium", "high"):
            issues.append("invalid_label")

        # Check: not empty
        if not ex["input"].strip():
            issues.append("empty_input")

        if issues:
            rejected.append({"example": ex, "issues": issues})
        else:
            valid.append(ex)

    return {
        "valid": valid,
        "rejected": rejected,
        "valid_count": len(valid),
        "rejected_count": len(rejected),
        "acceptance_rate": len(valid) / max(len(synthetic), 1),
    }


def demonstrate_synthetic_data():
    """
    Generate synthetic training data from seed examples and validate quality.
    """
    print("=" * 60)
    print("SYNTHETIC DATA GENERATION: 5 Seeds to 50 Examples")
    print("=" * 60)
    print()

    # Show seeds
    print(f"SEED EXAMPLES ({len(SEED_EXAMPLES)}):")
    print("-" * 40)
    for i, seed in enumerate(SEED_EXAMPLES, 1):
        print(f"  [{i}] Input:  {seed['input'][:60]}")
        print(f"      Output: {seed['output']}")
        print()

    client = OllamaClient()
    all_synthetic = []
    all_validation = {"valid": [], "rejected": []}

    # Generate in batches of 10
    num_batches = 5
    per_batch = 10

    print(f"\nGenerating {num_batches} batches of {per_batch} examples each...")
    print()

    for batch in range(num_batches):
        print(f"  Batch {batch + 1}/{num_batches}...", end=" ", flush=True)
        start = time.time()

        try:
            synthetic = generate_synthetic_examples(
                client, SEED_EXAMPLES, num_to_generate=per_batch,
            )
            elapsed = time.time() - start
            print(f"generated {len(synthetic)} examples in {elapsed:.1f}s")

            # Validate
            validation = validate_synthetic_examples(synthetic, SEED_EXAMPLES)
            all_synthetic.extend(synthetic)
            all_validation["valid"].extend(validation["valid"])
            all_validation["rejected"].extend(validation["rejected"])

        except Exception as e:
            print(f"error: {e}")

    # ── Results ───────────────────────────────────────────────────

    print(f"\n{'='*60}")
    print("GENERATION RESULTS")
    print("=" * 60)

    total_generated = len(all_synthetic)
    total_valid = len(all_validation["valid"])
    total_rejected = len(all_validation["rejected"])

    print(f"\n  Seeds:     {len(SEED_EXAMPLES)}")
    print(f"  Generated: {total_generated}")
    print(f"  Valid:     {total_valid}")
    print(f"  Rejected:  {total_rejected}")
    if total_generated > 0:
        print(f"  Acceptance rate: {total_valid / total_generated * 100:.1f}%")

    # Show some valid examples
    print(f"\n  SAMPLE VALID EXAMPLES:")
    for ex in all_validation["valid"][:5]:
        print(f"    Input:  {ex['input'][:60]}")
        print(f"    Output: {ex['output']}")
        print()

    # Show rejected with reasons
    if all_validation["rejected"]:
        print(f"  REJECTED EXAMPLES:")
        for rej in all_validation["rejected"][:3]:
            print(f"    Input:  {rej['example']['input'][:60]}")
            print(f"    Issues: {', '.join(rej['issues'])}")
            print()

    # Label distribution
    if all_validation["valid"]:
        label_counts = {}
        for ex in all_validation["valid"]:
            label_counts[ex["output"]] = label_counts.get(ex["output"], 0) + 1
        print(f"  LABEL DISTRIBUTION:")
        for label, count in sorted(label_counts.items()):
            pct = count / total_valid * 100
            bar = "#" * int(pct / 2)
            print(f"    {label:>6}: {count:3d} ({pct:5.1f}%) {bar}")

    # Final dataset
    final_dataset = SEED_EXAMPLES + all_validation["valid"]
    print(f"\n  FINAL DATASET SIZE: {len(final_dataset)} examples")
    print(f"    ({len(SEED_EXAMPLES)} seeds + {total_valid} synthetic)")

    print("""
KEY LESSONS:

1. SEED QUALITY MATTERS: The LLM mirrors the quality of your seeds.
   Garbage seeds produce garbage synthetic data.

2. VALIDATION IS MANDATORY: Not every generated example is usable.
   Always validate before adding to your training set.

3. DIVERSITY TAKES EFFORT: You may need multiple batches with varied
   prompts to get good coverage across categories.

4. DIMINISHING RETURNS: After ~50 examples, adding more synthetic
   data has less impact than improving quality of existing examples.

5. HUMAN REVIEW: For production datasets, have a human review a
   sample of synthetic examples before training.

--> Next: Run data_validation.py for comprehensive dataset checks.
""")

    # Save
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "synthetic_data.json", "w") as f:
        json.dump({
            "seeds": SEED_EXAMPLES,
            "generated": all_synthetic,
            "validation": {
                "valid_count": total_valid,
                "rejected_count": total_rejected,
                "valid_examples": all_validation["valid"],
                "rejected_examples": all_validation["rejected"],
            },
            "final_dataset_size": len(final_dataset),
        }, f, indent=2)

    print(f"Results saved to {results_dir / 'synthetic_data.json'}")


if __name__ == "__main__":
    demonstrate_synthetic_data()
