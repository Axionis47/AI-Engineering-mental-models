# Capstone: OrbitOps Production Agent

> A small but real system that exercises the full stack.

## What You Get

- RAG over local docs
- Tool use with routing
- Memory + context assembly
- Eval suite + CI gate
- LLMOps artifacts

---

## Quick Start

```bash
# Build the RAG index
python3 capstone/rag/ingest.py

# Run the demo
python3 -m capstone.app.demo
```

Requires Ollama running locally.

---

## Run the Capstone Eval Suite

```bash
python3 capstone/evals/run_evals.py
python3 phase-07-agentic-evals/scripts/stats_report.py \
  --results capstone/evals/results/results.jsonl \
  --out capstone/evals/results/stats_report.json
```

---

## Architecture

See `capstone/ARCHITECTURE.md`.
