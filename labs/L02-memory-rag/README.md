# L02: Memory and Retrieval Fundamentals

## Objective

Compare naive retrieval approaches with stronger retrieval choices and document quality-vs-cost tradeoffs.

## Timebox (90 minutes)

1. 10 min: context and memory framing
2. 55 min: retrieval experiments
3. 15 min: artifact write-up
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L02
```

Manual command sequence:

```bash
python3 interview-prep/run_module.py phase-02-memory-context/03-vector-stores/naive_search.py
python3 interview-prep/run_module.py phase-02-memory-context/03-vector-stores/faiss_intro.py
python3 interview-prep/run_module.py phase-02-memory-context/03-vector-stores/rag_minimal.py
```

## Required Artifacts

- `labs/results/L02/retrieval_tradeoff.md`
- `labs/results/L02/checkoff.json`

## Pass Gate

- Shows at least one quality vs token-cost tradeoff.
- Identifies one retrieval bottleneck and a better alternative.
