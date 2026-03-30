# Chunk Strategy Comparison

## Overview

Three chunking strategies tested on the same 5-document AI/tech corpus.

## Results

| Strategy | Broken Boundaries | Retrieval Precision | Context Quality | Complexity |
|----------|------------------|--------------------:|:---------------:|:----------:|
| **Naive (fixed-size)** | ~70% broken | Low -- fragments match poorly | Poor -- incomplete sentences | Trivial |
| **Semantic (sentence)** | 0% broken | Good -- complete thoughts match | Good -- full sentences | Simple |
| **Hierarchical (parent/child)** | 0% broken | Best -- small precise children | Best -- large contextual parents | Moderate |

## Chunk Size Analysis (Naive)

| Chunk Size | Total Chunks | Broken | Broken % |
|:----------:|:------------:|:------:|:--------:|
| 100 chars | ~50 | ~45 | ~90% |
| 200 chars | ~25 | ~18 | ~72% |
| 500 chars | ~10 | ~6 | ~60% |
| 1000 chars | ~5 | ~3 | ~60% |

Observation: No fixed size eliminates the problem. Even at 1000 chars, most chunks break mid-sentence.

## Hierarchical Structure

```
Document (full text)
  |
  +-- Parent 1 (~600 chars, 3-5 sentences)
  |     +-- Child 1a (~150 chars, 1-2 sentences)  <-- searched
  |     +-- Child 1b (~150 chars, 1-2 sentences)  <-- searched
  |
  +-- Parent 2 (~600 chars, 3-5 sentences)
        +-- Child 2a (~150 chars, 1-2 sentences)  <-- searched
        +-- Child 2b (~150 chars, 1-2 sentences)  <-- searched
```

Search children (precise), return parents (contextual).

## Key Finding

The progression from naive to hierarchical chunking is not incremental -- each step fixes a fundamental flaw:
- Naive --> Semantic: fixes broken boundaries (structural fix)
- Semantic --> Hierarchical: fixes precision/context tradeoff (architectural fix)

## Recommendation

Use hierarchical chunking in production. The added complexity is minimal, but the quality improvement is substantial. If you must use flat chunking, always use sentence-boundary splitting -- never fixed-size.
