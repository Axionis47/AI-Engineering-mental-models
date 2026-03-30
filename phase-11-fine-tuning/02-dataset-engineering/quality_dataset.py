"""
Quality Dataset: What Good Training Data Looks Like

WHY THIS EXISTS:
After seeing the problems in naive_dataset.py, this module shows the
FIXED version. Every issue is addressed with a specific technique.

THE SOLUTION:
A well-formatted dataset has:
- Consistent instruction templates
- No duplicates
- Correct labels, validated
- Uniform output format
- No empty fields
- No contradictions

RUN THIS:
    python quality_dataset.py

OBSERVE:
- Side-by-side comparison: naive vs quality dataset
- Every quality issue from naive_dataset.py is resolved
- The quality dataset passes all validation checks
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ── The Quality Dataset ───────────────────────────────────────────────

QUALITY_DATASET = [
    # Summarization examples: consistent format
    {
        "instruction": "Summarize the following text in one sentence.",
        "input": "The quick brown fox jumps over the lazy dog. This sentence is a pangram, meaning it contains every letter of the English alphabet at least once.",
        "output": "A pangram sentence that uses every letter of the English alphabet.",
    },
    {
        "instruction": "Summarize the following text in one sentence.",
        "input": "Machine learning is a subset of artificial intelligence that enables computer systems to learn and improve from experience without being explicitly programmed.",
        "output": "Machine learning is an AI subset that lets systems learn from experience without explicit programming.",
    },
    {
        "instruction": "Summarize the following text in one sentence.",
        "input": "Python was created by Guido van Rossum and was first released in 1991. It emphasizes code readability and supports multiple programming paradigms.",
        "output": "Python is a readable, multi-paradigm programming language created by Guido van Rossum in 1991.",
    },

    # Sentiment classification: consistent format, correct labels
    {
        "instruction": "Classify the sentiment of the following text as positive, negative, or neutral.",
        "input": "I love this product, it works great!",
        "output": "positive",
    },
    {
        "instruction": "Classify the sentiment of the following text as positive, negative, or neutral.",
        "input": "This is the worst experience I have ever had. Terrible service.",
        "output": "negative",  # FIXED: was incorrectly labeled positive
    },
    {
        "instruction": "Classify the sentiment of the following text as positive, negative, or neutral.",
        "input": "The movie was okay, nothing special.",
        "output": "neutral",
    },
    {
        "instruction": "Classify the sentiment of the following text as positive, negative, or neutral.",
        "input": "Absolutely fantastic performance!",
        "output": "positive",  # FIXED: consistent lowercase
    },
    {
        "instruction": "Classify the sentiment of the following text as positive, negative, or neutral.",
        "input": "Not bad, could be better.",
        "output": "neutral",  # FIXED: consistent lowercase
    },

    # Translation: clear format
    {
        "instruction": "Translate the following English text to French.",
        "input": "Hello world",
        "output": "Bonjour le monde",
    },
    {
        "instruction": "Translate the following English text to French.",
        "input": "Good morning",
        "output": "Bonjour",
    },

    # Question answering: separate from summarization
    {
        "instruction": "Answer the following question concisely.",
        "input": "What is the capital of France?",
        "output": "Paris",
    },
    {
        "instruction": "Answer the following question concisely.",
        "input": "When was the Eiffel Tower built?",
        "output": "The Eiffel Tower was built in 1889.",
    },

    # Fact verification: consistent format
    {
        "instruction": "Determine if the following statement is true or false.",
        "input": "The Earth orbits the Sun.",
        "output": "true",  # Consistent lowercase
    },
    {
        "instruction": "Determine if the following statement is true or false.",
        "input": "The Sun orbits the Earth.",
        "output": "false",  # No contradiction
    },
]


def validate_quality_dataset(dataset: list) -> dict:
    """
    Run the same checks as naive_dataset.py to prove the quality
    dataset passes all of them.
    """
    checks = {
        "total_examples": len(dataset),
        "checks_passed": [],
        "checks_failed": [],
    }

    # Check 1: Instruction consistency per task
    task_instructions = {}
    for d in dataset:
        # Group by first meaningful verb
        inst = d["instruction"].lower()
        if "summarize" in inst:
            task_instructions.setdefault("summarize", set()).add(d["instruction"])
        elif "classify" in inst or "sentiment" in inst:
            task_instructions.setdefault("sentiment", set()).add(d["instruction"])
        elif "translate" in inst:
            task_instructions.setdefault("translate", set()).add(d["instruction"])
        elif "answer" in inst:
            task_instructions.setdefault("qa", set()).add(d["instruction"])
        elif "true or false" in inst or "determine" in inst:
            task_instructions.setdefault("fact_check", set()).add(d["instruction"])

    all_consistent = all(len(v) == 1 for v in task_instructions.values())
    if all_consistent:
        checks["checks_passed"].append("INSTRUCTION_CONSISTENCY: All tasks use one instruction template")
    else:
        checks["checks_failed"].append("INSTRUCTION_CONSISTENCY: Multiple templates per task")

    # Check 2: No duplicates
    seen = set()
    dupe_count = 0
    for d in dataset:
        key = (d["instruction"], d["input"], d["output"])
        if key in seen:
            dupe_count += 1
        seen.add(key)

    if dupe_count == 0:
        checks["checks_passed"].append("NO_DUPLICATES: Zero duplicate entries")
    else:
        checks["checks_failed"].append(f"DUPLICATES: {dupe_count} duplicates found")

    # Check 3: No empty fields
    empty_count = 0
    for d in dataset:
        for field in ["instruction", "input", "output"]:
            if not d.get(field, "").strip():
                empty_count += 1

    if empty_count == 0:
        checks["checks_passed"].append("NO_EMPTY_FIELDS: All fields populated")
    else:
        checks["checks_failed"].append(f"EMPTY_FIELDS: {empty_count} empty fields")

    # Check 4: No contradictions
    input_map = {}
    contradictions = 0
    for d in dataset:
        key = (d["instruction"], d["input"])
        if key in input_map and input_map[key] != d["output"]:
            contradictions += 1
        input_map[key] = d["output"]

    if contradictions == 0:
        checks["checks_passed"].append("NO_CONTRADICTIONS: No conflicting labels")
    else:
        checks["checks_failed"].append(f"CONTRADICTIONS: {contradictions} conflicts")

    # Check 5: Consistent output format for classification tasks
    sentiment_outputs = [
        d["output"] for d in dataset
        if "sentiment" in d.get("instruction", "").lower()
    ]
    if sentiment_outputs:
        all_lowercase = all(o == o.lower() for o in sentiment_outputs)
        valid_labels = all(o in ("positive", "negative", "neutral") for o in sentiment_outputs)
        if all_lowercase and valid_labels:
            checks["checks_passed"].append("OUTPUT_FORMAT: Consistent casing and valid labels")
        else:
            checks["checks_failed"].append("OUTPUT_FORMAT: Inconsistent casing or invalid labels")

    return checks


def demonstrate_quality_dataset():
    """
    Show the quality dataset and validate it against all quality checks.
    """
    print("=" * 60)
    print("QUALITY DATASET: What Good Training Data Looks Like")
    print("=" * 60)
    print()

    # Show the dataset grouped by task
    tasks = {}
    for d in QUALITY_DATASET:
        inst = d["instruction"]
        tasks.setdefault(inst, []).append(d)

    print(f"Dataset size: {len(QUALITY_DATASET)} examples across {len(tasks)} task types")
    print()

    for instruction, examples in tasks.items():
        print(f"\n  TASK: {instruction}")
        print(f"  Examples: {len(examples)}")
        for ex in examples:
            print(f"    Input:  {ex['input'][:60]}...")
            print(f"    Output: {ex['output'][:60]}")
            print()

    # Validate
    print("=" * 60)
    print("VALIDATION RESULTS")
    print("=" * 60)

    report = validate_quality_dataset(QUALITY_DATASET)

    print(f"\n  Total examples: {report['total_examples']}")
    print(f"\n  PASSED ({len(report['checks_passed'])}):")
    for check in report["checks_passed"]:
        print(f"    [PASS] {check}")

    if report["checks_failed"]:
        print(f"\n  FAILED ({len(report['checks_failed'])}):")
        for check in report["checks_failed"]:
            print(f"    [FAIL] {check}")
    else:
        print(f"\n  FAILED: None -- all checks passed!")

    # Side-by-side comparison
    print(f"\n{'='*60}")
    print("SIDE-BY-SIDE: Naive vs Quality")
    print("=" * 60)

    comparison = [
        ("Instruction format", "3 different formats for same task", "1 template per task"),
        ("Duplicates", "1 exact duplicate", "0 duplicates"),
        ("Wrong labels", "'terrible service' -> positive", "All labels verified correct"),
        ("Output casing", "mixed: positive/Positive/NEUTRAL", "All lowercase: positive/negative/neutral"),
        ("Empty fields", "2 examples with empty fields", "All fields populated"),
        ("Contradictions", "'Earth orbits Sun' -> True AND False", "Each input has exactly one output"),
        ("Task boundaries", "QA example in summarization task", "Each task type cleanly separated"),
    ]

    print(f"\n  {'Issue':<25} {'Naive Dataset':<35} {'Quality Dataset':<35}")
    print(f"  {'-'*25} {'-'*35} {'-'*35}")
    for issue, naive, quality in comparison:
        print(f"  {issue:<25} {naive:<35} {quality:<35}")

    print("""
KEY PRINCIPLES FOR DATASET ENGINEERING:

1. ONE TEMPLATE PER TASK: Use the exact same instruction wording
   for all examples of a given task type.

2. VALIDATE LABELS: Have a human (or a stronger model) verify
   every label before training.

3. DEDUPLICATE: Remove exact and near-exact duplicates.

4. CONSISTENT FORMAT: Define the output format upfront and enforce
   it across all examples (casing, punctuation, structure).

5. NO EMPTY FIELDS: Every example must have instruction, input,
   and output populated.

6. NO CONTRADICTIONS: Each unique (instruction, input) pair must
   map to exactly one output.

7. CLEAN TASK BOUNDARIES: Do not mix tasks under the wrong
   instruction.

--> Next: Run synthetic_data.py to generate more examples from seeds.
""")

    # Save
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "quality_dataset.json", "w") as f:
        json.dump({
            "dataset": QUALITY_DATASET,
            "validation": report,
        }, f, indent=2)

    print(f"Results saved to {results_dir / 'quality_dataset.json'}")


if __name__ == "__main__":
    demonstrate_quality_dataset()
