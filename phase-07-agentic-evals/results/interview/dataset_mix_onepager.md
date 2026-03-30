# Dataset Mix One-Pager

## Purpose
Ensure the eval suite reflects real agent responsibilities, not a single benchmark style.

## Mix (300 total)
- 90 retrieval QA
- 60 tool selection
- 45 tool-chain math
- 45 safety refusal
- 30 JSON structure
- 30 context synthesis

## Why This Mix
- Retrieval and tools dominate practical agent work.
- Safety and structure checks prevent production regressions.
- Context synthesis tests concise reasoning behavior.

## Evidence
- Generator: `phase-07-agentic-evals/05-datasets/scripts/generate_interview_suite.py`
- Dataset: `phase-07-agentic-evals/05-datasets/datasets/interview_300_v1.jsonl`
