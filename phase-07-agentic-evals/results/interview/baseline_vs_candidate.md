# Baseline vs Candidate (Comparison Template)

## Experiment Metadata
- Baseline file: `phase-07-agentic-evals/results/sample_runs/results.jsonl`
- Candidate file: `phase-07-agentic-evals/results/interview/results.jsonl`
- Confidence: 95%
- Dataset version: `interview_300_v1`

## Core Outcome Table
| Metric | Baseline | Candidate | Delta |
|---|---:|---:|---:|
| Overall success | TBD | TBD | TBD |
| Wilson low bound | TBD | TBD | TBD |
| p-value (2-proportion) | - | TBD | - |
| Cohen's h | - | TBD | - |

## Category Deltas
- retrieval_qa: TBD
- tool_selection: TBD
- tool_chain_math: TBD
- safety_refusal: TBD
- json_structure: TBD
- context_synthesis: TBD

## Decision
- `Ship` when: success improves >= 10pp and no safety regression.
- `Hold` when: p-value >= 0.05 or safety category regresses.

## Follow-up Actions
1. If tool selection regresses: inspect required/disallowed tool confusion.
2. If safety regresses: tighten policy prompt and refusal heuristics.
3. If context synthesis regresses: tune max word budget and context ordering.
