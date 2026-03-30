# Module 01 Results: RAG vs Fine-Tuning Comparison

## Experiment

We asked the same 6 domain-specific questions about company policies using two approaches:

1. **RAG**: Retrieve the relevant policy document, include it in the prompt, generate an answer.
2. **Simulated Fine-Tuning**: Ask the model directly with no context, as if knowledge were baked in.

## Key Findings

### RAG Approach
- Answers are **grounded** in actual policy text
- Can cite specific numbers (e.g., "$500 stipend", "20 days PTO")
- Adds latency from retrieval step (~50-200ms overhead)
- Knowledge is **updatable** without retraining

### Simulated Fine-Tuning Approach
- Answers are **plausible but fabricated** -- the model invents policies
- Cannot cite specific numbers because it does not know them
- No retrieval overhead -- slightly faster inference
- Knowledge is **frozen** at training time

## The Decision Matrix

| Factor | RAG | Fine-Tuning |
|--------|-----|-------------|
| Knowledge injection | Excellent | Poor (hallucination risk) |
| Behavior change | Not applicable | Excellent |
| Updatability | Easy (swap docs) | Hard (retrain model) |
| Latency | Higher (retrieval step) | Lower (no retrieval) |
| Cost | Low (no training) | High (GPU hours) |
| Traceability | High (can cite sources) | Low (black box) |

## Recommendation

For knowledge-grounded tasks: **use RAG**.
For behavior/format/style tasks: **consider fine-tuning**.
For most tasks: **start with prompt engineering**.

## Generated Files
- `rag_vs_finetune.json` -- Raw comparison results
- `decision_matrix.json` -- Decision tree scenario results
