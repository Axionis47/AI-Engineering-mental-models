"""
Dataset Validation: Comprehensive Quality Checks

WHY THIS EXISTS:
Before you train on ANY dataset, run it through validation. This module
checks for every common issue: duplicates, empty fields, format
consistency, length distribution, label balance, and more.

THE PROBLEM:
Subtle data issues do not cause errors -- they silently degrade your
fine-tuned model. A model trained on imbalanced data learns bias.
A model trained on inconsistent formats produces inconsistent outputs.

RUN THIS:
    python data_validation.py

OBSERVE:
- Comprehensive validation report for a sample dataset
- Issues flagged with severity levels
- Length distribution analysis
- Label balance check
"""

from pathlib import Path
import sys
import json
import math

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ── Sample Dataset for Validation ─────────────────────────────────────

SAMPLE_DATASET = [
    {"instruction": "Classify the email intent.", "input": "I need to reset my password for the admin portal.", "output": "account_access"},
    {"instruction": "Classify the email intent.", "input": "When is the next team meeting scheduled?", "output": "scheduling"},
    {"instruction": "Classify the email intent.", "input": "Please find attached the Q3 report.", "output": "information"},
    {"instruction": "Classify the email intent.", "input": "I need to reset my password for the admin portal.", "output": "account_access"},  # Duplicate
    {"instruction": "Classify the email intent.", "input": "Can you approve my expense report for the NYC trip?", "output": "approval"},
    {"instruction": "Classify the email intent.", "input": "The printer on floor 3 is not working again.", "output": "technical_support"},
    {"instruction": "Classify the email intent.", "input": "Hi", "output": "greeting"},  # Very short input
    {"instruction": "Classify the email intent.", "input": "I want to complain about the new policy change regarding remote work because it is unfair and does not consider the needs of employees who live far from the office and have been working remotely successfully for the past three years and I think this should be reconsidered by management as soon as possible before more people decide to leave the company.", "output": "complaint"},  # Very long input
    {"instruction": "Classify the email intent.", "input": "Can we reschedule our 1:1 to Thursday?", "output": "scheduling"},
    {"instruction": "Classify the email intent.", "input": "The new feature looks great! Well done team.", "output": "feedback"},
    {"instruction": "Classify the email intent.", "input": "I am resigning effective two weeks from today.", "output": "hr"},
    {"instruction": "Classify the email intent.", "input": "Please update the DNS records for our domain.", "output": "technical_support"},
    {"instruction": "Classify the email intent.", "input": "Happy birthday! Hope you have a great day.", "output": "personal"},
    {"instruction": "Classify the email intent.", "input": "We need to discuss the budget for Q4.", "output": "scheduling"},  # Arguably wrong label
    {"instruction": "Classify the email intent.", "input": "Is the office kitchen microwave broken?", "output": "technical_support"},
    {"instruction": "Classify the email intent.", "input": "Forwarding the contract for your review and signature.", "output": "approval"},
    {"instruction": "Classify the email intent.", "input": "Out of office until January 5th.", "output": "information"},
    {"instruction": "Classify the email intent.", "input": "Thanks!", "output": "feedback"},  # Very short
    {"instruction": "Classify the email intent.", "input": "I lost my badge and cannot enter the building.", "output": "account_access"},
    {"instruction": "Classify the email intent.", "input": "Let us set up a call to review the proposal.", "output": "scheduling"},
]


def check_duplicates(dataset: list) -> dict:
    """Check for exact and near-duplicate entries."""
    exact_dupes = []
    seen = {}

    for i, d in enumerate(dataset):
        key = (d["instruction"], d["input"], d["output"])
        if key in seen:
            exact_dupes.append({"index": i, "duplicate_of": seen[key]})
        else:
            seen[key] = i

    # Near-duplicates: same input, possibly different output
    input_map = {}
    near_dupes = []
    for i, d in enumerate(dataset):
        inp = d["input"].lower().strip()
        if inp in input_map:
            prev_idx = input_map[inp]
            if dataset[prev_idx]["output"] != d["output"]:
                near_dupes.append({
                    "index_a": prev_idx,
                    "index_b": i,
                    "input": d["input"][:50],
                    "output_a": dataset[prev_idx]["output"],
                    "output_b": d["output"],
                })
        else:
            input_map[inp] = i

    return {
        "exact_duplicates": len(exact_dupes),
        "near_duplicates": len(near_dupes),
        "details": {"exact": exact_dupes, "near": near_dupes},
        "passed": len(exact_dupes) == 0 and len(near_dupes) == 0,
    }


def check_empty_fields(dataset: list) -> dict:
    """Check for empty or whitespace-only fields."""
    empty = []
    for i, d in enumerate(dataset):
        for field in ["instruction", "input", "output"]:
            value = d.get(field, "")
            if not value.strip():
                empty.append({"index": i, "field": field})

    return {
        "empty_fields": len(empty),
        "details": empty,
        "passed": len(empty) == 0,
    }


def check_format_consistency(dataset: list) -> dict:
    """Check that instructions and output formats are consistent."""
    instructions = set(d["instruction"] for d in dataset)
    outputs = [d["output"] for d in dataset]
    unique_outputs = set(outputs)

    # Check output format consistency
    all_lowercase = all(o == o.lower() for o in outputs)
    all_single_word = all(len(o.split()) <= 2 for o in outputs)

    return {
        "unique_instructions": len(instructions),
        "unique_outputs": len(unique_outputs),
        "output_labels": sorted(unique_outputs),
        "all_lowercase_outputs": all_lowercase,
        "all_single_word_outputs": all_single_word,
        "passed": len(instructions) == 1 and all_lowercase,
    }


def check_length_distribution(dataset: list) -> dict:
    """Analyze the distribution of input and output lengths."""
    input_lengths = [len(d["input"].split()) for d in dataset]
    output_lengths = [len(d["output"].split()) for d in dataset]

    def stats(lengths):
        if not lengths:
            return {}
        sorted_l = sorted(lengths)
        n = len(sorted_l)
        mean = sum(sorted_l) / n
        variance = sum((x - mean) ** 2 for x in sorted_l) / n
        std = math.sqrt(variance)
        return {
            "min": sorted_l[0],
            "max": sorted_l[-1],
            "mean": round(mean, 1),
            "std": round(std, 1),
            "median": sorted_l[n // 2],
            "p10": sorted_l[int(n * 0.1)],
            "p90": sorted_l[int(n * 0.9)],
        }

    input_stats = stats(input_lengths)
    output_stats = stats(output_lengths)

    # Flag outliers (beyond 2 std from mean)
    outliers = []
    if input_stats:
        mean, std = input_stats["mean"], input_stats["std"]
        for i, length in enumerate(input_lengths):
            if std > 0 and abs(length - mean) > 2 * std:
                outliers.append({
                    "index": i,
                    "length": length,
                    "text_preview": dataset[i]["input"][:40],
                    "type": "too_short" if length < mean else "too_long",
                })

    return {
        "input_stats": input_stats,
        "output_stats": output_stats,
        "outliers": outliers,
        "outlier_count": len(outliers),
        "passed": len(outliers) == 0,
    }


def check_label_balance(dataset: list) -> dict:
    """Check the distribution of output labels."""
    label_counts = {}
    for d in dataset:
        label = d["output"]
        label_counts[label] = label_counts.get(label, 0) + 1

    total = len(dataset)
    label_pcts = {k: round(v / total * 100, 1) for k, v in label_counts.items()}

    # Check for severe imbalance
    if label_counts:
        max_count = max(label_counts.values())
        min_count = min(label_counts.values())
        imbalance_ratio = max_count / max(min_count, 1)
    else:
        imbalance_ratio = 0

    return {
        "label_counts": label_counts,
        "label_percentages": label_pcts,
        "num_labels": len(label_counts),
        "imbalance_ratio": round(imbalance_ratio, 1),
        "severely_imbalanced": imbalance_ratio > 5,
        "passed": imbalance_ratio <= 3,
    }


def run_full_validation(dataset: list) -> dict:
    """Run all validation checks and produce a comprehensive report."""
    return {
        "dataset_size": len(dataset),
        "checks": {
            "duplicates": check_duplicates(dataset),
            "empty_fields": check_empty_fields(dataset),
            "format_consistency": check_format_consistency(dataset),
            "length_distribution": check_length_distribution(dataset),
            "label_balance": check_label_balance(dataset),
        },
    }


def demonstrate_data_validation():
    """
    Run comprehensive validation on the sample dataset and display results.
    """
    print("=" * 60)
    print("DATASET VALIDATION: Comprehensive Quality Checks")
    print("=" * 60)
    print()

    print(f"Validating dataset with {len(SAMPLE_DATASET)} examples...")
    print()

    report = run_full_validation(SAMPLE_DATASET)

    # Display each check
    for check_name, result in report["checks"].items():
        status = "PASS" if result["passed"] else "FAIL"
        print(f"\n{'='*60}")
        print(f"  [{status}] {check_name.upper().replace('_', ' ')}")
        print(f"{'='*60}")

        if check_name == "duplicates":
            print(f"    Exact duplicates: {result['exact_duplicates']}")
            print(f"    Near duplicates:  {result['near_duplicates']}")
            if result["details"]["exact"]:
                for d in result["details"]["exact"]:
                    print(f"      Row {d['index']} is duplicate of row {d['duplicate_of']}")

        elif check_name == "empty_fields":
            print(f"    Empty fields found: {result['empty_fields']}")
            for d in result["details"]:
                print(f"      Row {d['index']}: empty '{d['field']}'")

        elif check_name == "format_consistency":
            print(f"    Unique instructions: {result['unique_instructions']}")
            print(f"    Unique output labels: {result['unique_outputs']}")
            print(f"    Labels: {result['output_labels']}")
            print(f"    All lowercase: {result['all_lowercase_outputs']}")

        elif check_name == "length_distribution":
            stats = result["input_stats"]
            print(f"    Input length (words):")
            print(f"      Min: {stats['min']}, Max: {stats['max']}, "
                  f"Mean: {stats['mean']}, Std: {stats['std']}")
            print(f"      P10: {stats['p10']}, Median: {stats['median']}, "
                  f"P90: {stats['p90']}")
            if result["outliers"]:
                print(f"    Outliers ({result['outlier_count']}):")
                for o in result["outliers"]:
                    print(f"      Row {o['index']}: {o['length']} words "
                          f"({o['type']}) -- '{o['text_preview']}...'")

        elif check_name == "label_balance":
            print(f"    Labels: {result['num_labels']}")
            print(f"    Imbalance ratio: {result['imbalance_ratio']}x "
                  f"(max/min count)")
            print(f"    Distribution:")
            for label, count in sorted(result["label_counts"].items(),
                                       key=lambda x: -x[1]):
                pct = result["label_percentages"][label]
                bar = "#" * int(pct / 2)
                print(f"      {label:>20}: {count:3d} ({pct:5.1f}%) {bar}")

    # Summary
    passed = sum(1 for r in report["checks"].values() if r["passed"])
    total = len(report["checks"])

    print(f"\n{'='*60}")
    print(f"VALIDATION SUMMARY: {passed}/{total} checks passed")
    print("=" * 60)

    if passed < total:
        print("\n  RECOMMENDED ACTIONS:")
        if not report["checks"]["duplicates"]["passed"]:
            print("  1. Remove duplicate entries (exact and near-duplicates)")
        if not report["checks"]["format_consistency"]["passed"]:
            print("  2. Standardize instruction templates and output formats")
        if not report["checks"]["length_distribution"]["passed"]:
            print("  3. Review length outliers -- too short or too long examples")
        if not report["checks"]["label_balance"]["passed"]:
            print("  4. Balance label distribution or use class weights during training")

    print("""
VALIDATION CHECKLIST FOR PRODUCTION DATASETS:

  [ ] No exact duplicates
  [ ] No near-duplicates (same input, different output)
  [ ] No empty fields
  [ ] Consistent instruction template
  [ ] Consistent output format (casing, structure)
  [ ] Input lengths within reasonable range
  [ ] Balanced label distribution (or intentionally weighted)
  [ ] Human spot-check on 10% of examples
  [ ] Train/validation/test split with no data leakage

--> Module 02 complete. Next: 03-lora-explained/full_finetune_cost.py
""")

    # Save
    results_dir = Path(__file__).parent / "results"
    results_dir.mkdir(exist_ok=True)

    with open(results_dir / "validation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print(f"Report saved to {results_dir / 'validation_report.json'}")


if __name__ == "__main__":
    demonstrate_data_validation()
