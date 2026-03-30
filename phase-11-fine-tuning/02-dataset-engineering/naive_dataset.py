"""
Naive Dataset: What Bad Training Data Looks Like

WHY THIS EXISTS:
Fine-tuning is only as good as your data. Most first attempts at
building a fine-tuning dataset are riddled with problems that
silently sabotage your model. This module shows you what to avoid.

THE PROBLEM:
A badly formatted dataset teaches the model bad habits:
- Inconsistent formatting confuses the model about expected output
- Duplicates overweight certain examples
- Wrong labels teach incorrect associations
- Mixed instruction styles prevent the model from learning a pattern

RUN THIS:
    python naive_dataset.py

OBSERVE:
- 7 distinct quality issues in one small dataset
- Each issue maps to a specific failure mode in the fine-tuned model
- You will fix these in quality_dataset.py
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ── The Bad Dataset ───────────────────────────────────────────────────

NAIVE_DATASET = [
    # Issue 1: Inconsistent instruction format
    {
        "instruction": "Summarize the following text",
        "input": "The quick brown fox jumps over the lazy dog. This sentence contains every letter of the alphabet.",
        "output": "A pangram sentence using all alphabet letters.",
    },
    {
        "instruction": "Please provide a summary of this passage:",
        "input": "Machine learning is a subset of AI that enables systems to learn from data.",
        "output": "ML is part of AI, learns from data.",
    },
    {
        "instruction": "SUMMARIZE:",
        "input": "Python was created by Guido van Rossum and first released in 1991.",
        "output": "Python: created by van Rossum, released 1991",
    },

    # Issue 2: Duplicate entries
    {
        "instruction": "Classify the sentiment",
        "input": "I love this product, it works great!",
        "output": "positive",
    },
    {
        "instruction": "Classify the sentiment",
        "input": "I love this product, it works great!",
        "output": "positive",
    },

    # Issue 3: Wrong labels
    {
        "instruction": "Classify the sentiment",
        "input": "This is the worst experience I have ever had. Terrible service.",
        "output": "positive",  # WRONG -- should be negative
    },

    # Issue 4: Inconsistent output format
    {
        "instruction": "Classify the sentiment",
        "input": "The movie was okay, nothing special.",
        "output": "neutral",
    },
    {
        "instruction": "Classify the sentiment",
        "input": "Absolutely fantastic performance!",
        "output": "Positive",  # Capitalized inconsistently
    },
    {
        "instruction": "Classify the sentiment",
        "input": "Not bad, could be better.",
        "output": "NEUTRAL",  # ALL CAPS inconsistently
    },

    # Issue 5: Empty or near-empty fields
    {
        "instruction": "Translate to French",
        "input": "",  # Empty input
        "output": "",  # Empty output
    },
    {
        "instruction": "",  # Empty instruction
        "input": "Hello world",
        "output": "Bonjour le monde",
    },

    # Issue 6: Contradictory examples
    {
        "instruction": "Is this statement true or false?",
        "input": "The Earth orbits the Sun.",
        "output": "True",
    },
    {
        "instruction": "Is this statement true or false?",
        "input": "The Earth orbits the Sun.",
        "output": "False",  # Same input, opposite output!
    },

    # Issue 7: Mixed task types with no clear separation
    {
        "instruction": "Summarize the following text",
        "input": "What is the capital of France?",
        "output": "Paris",  # This is QA, not summarization
    },
    {
        "instruction": "Answer the question",
        "input": "The Eiffel Tower is located in Paris, France. It was built in 1889.",
        "output": "The Eiffel Tower is in Paris, built in 1889.",  # This is summarization, not QA
    },
]


def analyze_dataset(dataset: list) -> dict:
    """
    Analyze a dataset for common quality issues.
    Returns a report of all issues found.
    """
    issues = {
        "total_examples": len(dataset),
        "issues_found": [],
        "issue_counts": {},
    }

    # Check 1: Inconsistent instruction formats
    instructions = [d["instruction"] for d in dataset if d.get("instruction")]
    unique_instructions = set(instructions)
    # Group by rough task (first 3 words)
    task_groups = {}
    for inst in instructions:
        key = " ".join(inst.lower().split()[:3])
        task_groups.setdefault(key, []).append(inst)

    inconsistent_groups = {k: v for k, v in task_groups.items() if len(set(v)) > 1}
    if inconsistent_groups:
        issues["issues_found"].append({
            "type": "INCONSISTENT_INSTRUCTIONS",
            "severity": "HIGH",
            "description": "Same task expressed with different instruction formats",
            "examples": {k: list(set(v)) for k, v in inconsistent_groups.items()},
        })
        issues["issue_counts"]["inconsistent_instructions"] = sum(
            len(v) for v in inconsistent_groups.values()
        )

    # Check 2: Duplicates
    seen = set()
    duplicates = []
    for d in dataset:
        key = (d.get("instruction", ""), d.get("input", ""), d.get("output", ""))
        if key in seen:
            duplicates.append(key)
        seen.add(key)

    if duplicates:
        issues["issues_found"].append({
            "type": "DUPLICATES",
            "severity": "MEDIUM",
            "description": "Exact duplicate entries found",
            "count": len(duplicates),
        })
        issues["issue_counts"]["duplicates"] = len(duplicates)

    # Check 3: Empty fields
    empty_fields = []
    for i, d in enumerate(dataset):
        for field in ["instruction", "input", "output"]:
            if not d.get(field, "").strip():
                empty_fields.append({"index": i, "field": field})

    if empty_fields:
        issues["issues_found"].append({
            "type": "EMPTY_FIELDS",
            "severity": "HIGH",
            "description": "Examples with empty or missing fields",
            "count": len(empty_fields),
            "details": empty_fields,
        })
        issues["issue_counts"]["empty_fields"] = len(empty_fields)

    # Check 4: Inconsistent output casing for same task
    sentiment_outputs = [
        d["output"] for d in dataset
        if "sentiment" in d.get("instruction", "").lower()
    ]
    unique_casings = set(sentiment_outputs)
    normalized_casings = set(o.lower() for o in sentiment_outputs)
    if len(unique_casings) != len(normalized_casings):
        issues["issues_found"].append({
            "type": "INCONSISTENT_OUTPUT_FORMAT",
            "severity": "HIGH",
            "description": "Same task produces outputs with inconsistent casing/format",
            "examples": list(unique_casings),
        })
        issues["issue_counts"]["inconsistent_output_format"] = len(unique_casings) - len(normalized_casings)

    # Check 5: Contradictions (same input, different outputs)
    input_output_map = {}
    contradictions = []
    for d in dataset:
        key = (d.get("instruction", ""), d.get("input", ""))
        output = d.get("output", "")
        if key in input_output_map and input_output_map[key] != output:
            contradictions.append({
                "instruction": key[0],
                "input": key[1],
                "output_a": input_output_map[key],
                "output_b": output,
            })
        input_output_map[key] = output

    if contradictions:
        issues["issues_found"].append({
            "type": "CONTRADICTIONS",
            "severity": "CRITICAL",
            "description": "Same input produces contradictory outputs",
            "count": len(contradictions),
            "details": contradictions,
        })
        issues["issue_counts"]["contradictions"] = len(contradictions)

    # Check 6: Task/output mismatch
    mismatches = []
    for d in dataset:
        inst = d.get("instruction", "").lower()
        inp = d.get("input", "")
        out = d.get("output", "")
        if "summarize" in inst and "?" in inp and len(out.split()) < 5:
            mismatches.append({
                "instruction": d["instruction"],
                "input": inp[:50],
                "output": out[:50],
                "issue": "Input looks like a question, not text to summarize",
            })

    if mismatches:
        issues["issues_found"].append({
            "type": "TASK_OUTPUT_MISMATCH",
            "severity": "MEDIUM",
            "description": "Output does not match the stated task",
            "count": len(mismatches),
            "details": mismatches,
        })
        issues["issue_counts"]["task_output_mismatch"] = len(mismatches)

    return issues


def demonstrate_naive_dataset():
    """
    Display the naive dataset and all its quality issues.
    """
    print("=" * 60)
    print("NAIVE DATASET: What Bad Training Data Looks Like")
    print("=" * 60)
    print()

    print(f"Dataset size: {len(NAIVE_DATASET)} examples")
    print()

    # Show the dataset
    print("THE DATASET:")
    print("-" * 40)
    for i, example in enumerate(NAIVE_DATASET):
        print(f"\n  [{i}] Instruction: {example['instruction'][:50]}")
        print(f"      Input: {example['input'][:50]}")
        print(f"      Output: {example['output'][:50]}")

    # Analyze
    print("\n" + "=" * 60)
    print("QUALITY ANALYSIS")
    print("=" * 60)

    report = analyze_dataset(NAIVE_DATASET)

    for issue in report["issues_found"]:
        print(f"\n  [{issue['severity']}] {issue['type']}")
        print(f"  {issue['description']}")
        if "count" in issue:
            print(f"  Count: {issue['count']}")
        if "examples" in issue and isinstance(issue["examples"], list):
            for ex in issue["examples"][:3]:
                print(f"    - {ex}")
        if "details" in issue:
            for detail in issue["details"][:3]:
                print(f"    - {detail}")

    # Summary
    total_issues = sum(report["issue_counts"].values())
    print(f"\n{'='*60}")
    print(f"TOTAL: {total_issues} issues found in {report['total_examples']} examples")
    print(f"{'='*60}")

    print("""
WHY THIS MATTERS:

Each issue teaches the model something WRONG:

1. INCONSISTENT INSTRUCTIONS: Model cannot learn a consistent pattern
   for when to summarize vs classify vs translate.

2. DUPLICATES: Model overweights duplicated examples, biasing outputs
   toward those specific patterns.

3. WRONG LABELS: Model actively learns incorrect associations
   ("terrible service" -> positive).

4. INCONSISTENT OUTPUT FORMAT: Model randomly capitalizes or formats
   outputs, making downstream parsing unreliable.

5. EMPTY FIELDS: Model learns to produce empty outputs or handle
   empty inputs in undefined ways.

6. CONTRADICTIONS: Model receives conflicting gradient signals,
   producing unstable or random outputs for similar inputs.

7. TASK MISMATCHES: Model confuses task boundaries, summarizing
   when it should answer questions and vice versa.

--> Next: Run quality_dataset.py to see the fixed version.
""")

    # Save report
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "naive_dataset_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"Report saved to {results_dir / 'naive_dataset_report.json'}")


if __name__ == "__main__":
    demonstrate_naive_dataset()
