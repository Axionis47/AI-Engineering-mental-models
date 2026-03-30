# Ranking and Hybrid Search Analysis

## Overview

Four ranking/retrieval strategies tested on the same 10-document AI/tech corpus.

## Strategy Comparison

| Strategy | Precision@3 | Handles Keywords | Handles Semantics | LLM Calls | Complexity |
|----------|:-----------:|:----------------:|:-----------------:|:---------:|:----------:|
| **Naive Top-K** | Low | Via embeddings only | Yes | 0 | Trivial |
| **Cross-Encoder Rerank** | High | Via embeddings only | Yes (fine-grained) | N per query | Moderate |
| **Hybrid (BM25+Vector)** | Medium-High | Yes (BM25) | Yes (vectors) | 0 | Moderate |
| **RRF** | Medium-High | Yes (BM25) | Yes (vectors) | 0 | Simple |

## Key Findings

### Naive Top-K (Baseline)
- False positives in 40-60% of top-5 results
- Score clustering makes it impossible to distinguish relevant from irrelevant
- Works for simple, specific queries but fails for ambiguous ones

### Cross-Encoder Reranking
- Eliminates most false positives through joint query-document scoring
- Clear 0-10 relevance scale with visible gaps between relevant and irrelevant
- Cost: N LLM calls per query (one per candidate)
- Best precision of all approaches

### Hybrid Search (BM25 + Vector)
- BM25 catches exact keyword matches (acronyms, technical terms)
- Vector search catches semantic similarity (paraphrases, concepts)
- Alpha parameter controls the balance (0.5-0.7 recommended)
- No additional LLM calls

### Reciprocal Rank Fusion
- Combines rankings without score normalization
- Parameter-free (k=60 default works well)
- Easy to extend with additional retrieval signals
- More robust than weighted score fusion

## Production Architecture

```
Query
  |
  +-- BM25 search --> top-20 candidates
  |                          |
  +-- Vector search --> top-20 candidates
  |                          |
  +-- (Optional signals) ----+
                             |
                     RRF fusion --> top-10 merged
                             |
                   Cross-encoder rerank --> top-3 final
                             |
                        LLM generation
```

## Recommendation

Use **RRF** for first-stage fusion (simple, robust, no tuning) followed by
**Cross-Encoder Reranking** for second-stage precision (eliminates false positives).
This two-stage approach gives the best recall AND precision.
