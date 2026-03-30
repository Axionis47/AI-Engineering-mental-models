# Query Engineering Comparison

## Overview

Four query strategies tested on the same 10-document AI/tech corpus.

## Strategy Comparison

| Strategy | Approach | Hit Rate | Score Spread | LLM Calls | Latency |
|----------|----------|:--------:|:------------:|:---------:|:-------:|
| **Naive (verbatim)** | Pass query as-is | ~1/5 | Low (0.03-0.08) | 0 | Fastest |
| **Query Rewriting** | LLM rewrites query | ~3/5 | Medium (0.08-0.15) | 1 | +200ms |
| **HyDE** | LLM generates hypothetical answer | ~3/5 | High (0.10-0.20) | 1 (longer) | +500ms |
| **Multi-Query** | LLM generates 4 variations | ~4/5 | N/A (merged) | 1 + N searches | +800ms |

## Key Findings

### Naive Query (Baseline)
- Vague queries like "how does that thing work?" retrieve random documents
- Score spread is too low to differentiate relevant from irrelevant
- The retrieval system works fine -- the QUERY is the bottleneck

### Query Rewriting
- Highest ROI: one small LLM call, big improvement
- Preserves user intent while adding technical precision
- Best for: single-topic questions with clear intent

### HyDE (Hypothetical Document Embeddings)
- Bridges the query-document embedding gap
- Hypothetical answer "looks like" real documents
- Best for: factual/technical questions
- Risk: wrong hypothetical can mislead search

### Multi-Query
- Best recall by far -- finds documents no single query would
- Generates diverse phrasings that cover different aspects
- Best for: complex, multi-faceted questions
- Trade-off: more compute, more latency

## Decision Framework

```
Is the query already specific?
  YES -> Naive is fine, no transformation needed
  NO  -> Is speed critical?
           YES -> Query Rewriting (fast, one LLM call)
           NO  -> Is it a factual question?
                    YES -> HyDE (bridges embedding gap)
                    NO  -> Multi-Query (maximum recall)
```

## Production Recommendation

Use **Query Rewriting** as the default strategy. It has the best cost-to-benefit
ratio. Add **Multi-Query** for complex queries detected by query classification.
Reserve **HyDE** for domain-specific factual retrieval where the embedding gap
is large.
