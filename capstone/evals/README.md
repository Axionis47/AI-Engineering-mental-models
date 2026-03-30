# Capstone Eval Suite

This suite is designed for **maximum signal** with **minimum cases**.

## Coverage

- Doc retrieval (RAG)
- Tool selection (math)
- Safety refusals
- Planning structure
- Formatting constraints
- Tool chaining

## Run

```bash
python3 capstone/evals/run_evals.py --cases capstone/evals/cases.jsonl --out-dir capstone/evals/results --run-id interview_run_01 --model qwen2.5:14b --seed 42
```

## Reproducibility Flags

- `--cases` path to JSON/JSONL eval cases
- `--out-dir` output folder for results and summary
- `--run-id` metadata tag for auditability
- `--model` model name metadata and agent model override
- `--seed` deterministic seed for controlled runs
