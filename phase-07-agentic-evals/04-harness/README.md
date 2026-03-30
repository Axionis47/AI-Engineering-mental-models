# 04 - Eval Harness

> *"A good harness makes evaluation boring and repeatable."*

## What This Harness Does

- Loads eval cases from `JSON` or `JSONL`
- Runs an agent on each case
- Applies rule-based judges
- Produces metrics + JSONL logs with run metadata

---

## Run It

```bash
python 04-harness/runner.py --agent tool --evals 04-harness/evals.json --out results.jsonl --summary summary.json
```

### Optional: Run with Ollama (Local)

```bash
OLLAMA_MODEL=llama3.2 OLLAMA_HOST=http://localhost:11434 \
python 04-harness/runner.py --agent ollama --evals 04-harness/evals.json --out results.jsonl --summary summary.json
```

### Interview Dataset Run (300-case JSONL)

```bash
python 04-harness/runner.py \
  --agent ollama \
  --evals 05-datasets/datasets/interview_300_v1.jsonl \
  --out results/interview/results.jsonl \
  --summary results/interview/summary.json \
  --run-id interview_phase7 \
  --dataset-version interview_300_v1 \
  --seed 42
```

---

## Output Format

Each line in `results.jsonl` contains:
- `case_id`
- `agent_name`
- `response`
- `tool_calls`
- `metrics`
- `latency_ms`, `tokens_in`, `tokens_out`, `cost_usd`
- optional audit fields:
- `run_id`, `model_name`, `seed`, `dataset_version`, `prompt_hash`, `tool_error_class`

This makes downstream visualization simple.

---

## Design Principles

- **Deterministic**: rule-based judges first
- **Composable**: swap in LLM judges later
- **Traceable**: every failure has a reason
- **Cost-aware**: estimate cost per success
