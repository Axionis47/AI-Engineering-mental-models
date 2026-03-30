# Pipeline Benchmark

## Overview

Comparison of naive vs production RAG pipeline across evaluation dimensions.

## Pipeline Architecture Comparison

| Feature | Naive Pipeline | Production Pipeline |
|---------|:--------------:|:-------------------:|
| Query Rewriting | No | Yes (LLM-powered) |
| Keyword Search | No | Yes (BM25) |
| Vector Search | Yes (cosine top-k) | Yes (cosine top-k) |
| Score Fusion | N/A | RRF (rank-based) |
| Reranking | No | Yes (cross-encoder/LLM) |
| Iterative Retrieval | No | Optional (for complex queries) |
| Self-Reflection | No | Optional (Self-RAG) |
| Evaluation | No | Yes (faithfulness/relevance/completeness) |

## Expected Scores (LLM-as-Judge, 1-5 scale)

| Dimension | Naive Pipeline | Production Pipeline | Delta |
|-----------|:--------------:|:-------------------:|:-----:|
| Faithfulness | ~3.0/5 | ~4.2/5 | +1.2 |
| Relevance | ~2.8/5 | ~4.0/5 | +1.2 |
| Completeness | ~2.5/5 | ~3.8/5 | +1.3 |
| **Overall** | **~2.8/5** | **~4.0/5** | **+1.2** |

## Stage-by-Stage Impact

Each production pipeline stage addresses a specific failure mode:

| Stage | Addresses | Impact on Score |
|-------|-----------|:---------------:|
| Query Rewriting | Vague queries | Relevance +0.5 |
| Hybrid Search | Keyword misses | Relevance +0.3 |
| RRF Fusion | Score normalization | Relevance +0.2 |
| Cross-Encoder Rerank | False positives | Faithfulness +0.5, Relevance +0.3 |
| Iterative Retrieval | Incomplete coverage | Completeness +0.5 |
| Citation Prompting | Ungrounded claims | Faithfulness +0.3 |

## Cost Analysis

| Pipeline | LLM Calls per Query | Avg Latency | Quality |
|----------|:-------------------:|:-----------:|:-------:|
| Naive | 1 | ~500ms | Low |
| Production (basic) | 4-6 | ~2s | High |
| Production (full) | 8-12 | ~4s | Highest |

## Key Takeaways

1. The production pipeline is 4-8x slower but delivers ~40% better quality scores
2. Query rewriting alone provides the biggest single improvement
3. Cross-encoder reranking provides the second biggest improvement
4. Evaluation enables continuous pipeline optimization
5. Not every query needs the full pipeline -- route by complexity

## Recommendation

Deploy a **tiered pipeline**:
- Tier 1 (simple queries): Query rewriting + vector search + generation
- Tier 2 (medium queries): Add hybrid search + RRF + reranking
- Tier 3 (complex queries): Add iterative retrieval + self-reflection

Use query complexity classification to route to the appropriate tier.
