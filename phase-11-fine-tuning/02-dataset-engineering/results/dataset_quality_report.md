# Module 02 Results: Dataset Engineering Quality Report

## Experiment

We built three datasets and analyzed them for quality:

1. **Naive Dataset**: 16 examples with 7 distinct quality issues
2. **Quality Dataset**: 15 examples, all checks passing
3. **Synthetic Dataset**: 5 seeds expanded to ~50 examples via LLM generation

## Quality Issues Found in Naive Dataset

| Issue | Severity | Impact on Fine-Tuning |
|-------|----------|----------------------|
| Inconsistent instructions | HIGH | Model cannot learn a stable task pattern |
| Duplicates | MEDIUM | Overweights specific examples, biases outputs |
| Wrong labels | CRITICAL | Model learns incorrect associations |
| Inconsistent output format | HIGH | Unparseable outputs at inference time |
| Empty fields | HIGH | Undefined behavior on edge cases |
| Contradictions | CRITICAL | Conflicting gradients, unstable training |
| Task mismatches | MEDIUM | Blurred task boundaries |

## Synthetic Data Generation

- **Seeds**: 5 hand-crafted examples
- **Target**: 50 synthetic examples via LLM
- **Acceptance rate**: Typically 60-80% pass validation
- **Key finding**: Quality of seeds directly determines quality of synthetic data

## Validation Checks

Production datasets should pass ALL of:
- No duplicates (exact or near)
- No empty fields
- Consistent instruction templates
- Consistent output format
- Reasonable length distribution
- Balanced label distribution
- Human spot-check on 10%+

## Generated Files

- `naive_dataset_report.json` -- Issues found in the bad dataset
- `quality_dataset.json` -- Clean dataset with validation results
- `synthetic_data.json` -- Generated examples and validation
- `validation_report.json` -- Full validation report on sample data
