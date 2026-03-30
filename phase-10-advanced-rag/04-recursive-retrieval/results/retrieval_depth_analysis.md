# Retrieval Depth Analysis

## Overview

Three retrieval depth strategies tested on complex, multi-hop queries.

## Strategy Comparison

| Strategy | Coverage (multi-hop) | Adaptiveness | Hallucination Risk | LLM Calls | Latency |
|----------|:-------------------:|:------------:|:-----------------:|:---------:|:-------:|
| **Single-Pass** | Low (1-2/3 docs) | None | High | 1 | Fastest |
| **Iterative** | High (2-3/3 docs) | Gap-filling | Medium | 3-7 | Medium |
| **Self-RAG** | Medium-High | Full adaptive | Low | 4-8 | Slowest |

## Key Findings

### Single-Pass (Baseline)
- Works well for simple, single-topic queries
- Fails on multi-hop questions needing 3+ documents
- No mechanism to identify or fill information gaps
- LLM either admits ignorance or hallucmates

### Iterative Retrieval
- Multiple retrieval rounds fill specific gaps
- LLM identifies missing information after each round
- Converges in 2-3 iterations for most queries
- Diminishing returns after 3 iterations

### Self-RAG
- Three reflection checkpoints: retrieve?, relevant?, supported?
- Skips retrieval for simple factual questions
- Filters irrelevant documents before generation
- Verifies answer is supported by evidence

## Query Complexity Classification

```
Simple query (single topic, direct answer)
  -> Single-pass is sufficient
  -> Example: "What is the transformer architecture?"

Medium query (2 topics, some reasoning)
  -> Iterative (2 rounds) recommended
  -> Example: "How does RAG use vector search to reduce hallucination?"

Complex query (3+ topics, multi-hop reasoning)
  -> Iterative (3 rounds) or Self-RAG
  -> Example: "Compare fine-tuning vs RAG with prompt engineering"
```

## Production Recommendation

Use **query complexity classification** to route queries:
- Simple queries: Single-pass (fast, cheap)
- Complex queries: Iterative retrieval (2-3 rounds)
- High-stakes queries: Self-RAG (maximum quality, hallucination checking)

The overhead of iterative/self-RAG is only justified for complex queries.
A classifier can detect complexity based on entity count, question type,
and query length.
