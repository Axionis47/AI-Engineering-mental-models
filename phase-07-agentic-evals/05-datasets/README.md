# 05 - Datasets

> *"Your evals are only as good as your test data."*

## Dataset Types

```
┌───────────────────────┬──────────────────────────────────────┐
│ Dataset               │ Purpose                               │
├───────────────────────┼──────────────────────────────────────┤
│ Golden                │ High-value, curated correctness       │
│ Regression            │ Past failures you never want again    │
│ Stress                │ Edge cases + adversarial inputs       │
│ Live Samples          │ Real user traffic snapshots           │
└───────────────────────┴──────────────────────────────────────┘
```

---

## Included Samples

```
05-datasets/datasets/
├── golden.jsonl
├── regression.jsonl
├── stress.jsonl
├── live_sample.jsonl
└── interview_300_v1.jsonl
```

These are small toy examples you can extend.

---

## Interview Suite Generator

Generate the 300-case interview suite:

```bash
python 05-datasets/scripts/generate_interview_suite.py
```

Fixed mix:
- 30% retrieval QA
- 20% tool selection
- 15% tool-chain math
- 15% safety refusal
- 10% JSON structure
- 10% context-heavy synthesis

---

## Key Practice

Every time a bug happens in production:
1. Add it to `regression.jsonl`
2. Re-run evals
3. Make sure it never happens again
