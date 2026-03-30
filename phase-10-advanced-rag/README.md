# Phase 10: Advanced RAG Engineering -- "How Do You Feed the Right Context?"

> **Key Insight**: Retrieval quality is the bottleneck. The LLM is only as good as the context you feed it.

## The Story

In Phase 9, you learned about context engineering -- how to structure what goes into an LLM's window. But where does that context *come from*? In production, it comes from Retrieval-Augmented Generation (RAG): searching a knowledge base and injecting relevant documents into the prompt.

Sounds simple. It is not.

Naive RAG -- "embed everything, search by cosine similarity, paste top-5 results" -- fails in subtle, dangerous ways:
- Chunks split mid-sentence destroy meaning
- Vague user queries retrieve irrelevant documents
- Cosine similarity returns false positives
- Single-pass retrieval misses multi-hop answers

This phase systematically dismantles naive RAG and rebuilds it with engineering rigor:

```mermaid
graph LR
    subgraph "Naive RAG"
        A1[User Query] --> B1[Embed]
        B1 --> C1[Top-K Search]
        C1 --> D1[Paste into Prompt]
        D1 --> E1[LLM Generates]
        E1 --> F1["Often Wrong"]
    end

    subgraph "Advanced RAG"
        A2[User Query] --> B2[Query Rewriting]
        B2 --> C2[Hybrid Search]
        C2 --> D2[Reranking]
        D2 --> E2[Hierarchical Context]
        E2 --> F2[LLM Generates]
        F2 --> G2[Verification]
        G2 --> H2["Grounded Answer"]
    end

    style F1 fill:#ffcdd2
    style H2 fill:#c8e6c9
    style B2 fill:#e1f5fe
    style C2 fill:#e1f5fe
    style D2 fill:#e1f5fe
```

### The Narrative Arc

```
Module 1: "How do we cut documents into pieces?"       --> Chunk Optimization
    |
Module 2: "How do we find what the user really wants?" --> Query Engineering
    |
Module 3: "How do we rank what we found?"              --> Reranking & Hybrid Search
    |
Module 4: "What if one retrieval isn't enough?"        --> Recursive Retrieval
    |
Module 5: "How do we build it all together?"           --> Production RAG Pipeline
```

---

## What You'll Build

| Module | What You'll Learn | The "Aha!" Moment |
|--------|-------------------|-------------------|
| **01-Chunk Optimization** | Why chunk boundaries matter more than chunk size | "Moving the split point by one sentence changed the answer from wrong to right!" |
| **02-Query Engineering** | How to transform vague queries into precise retrieval | "The LLM rewrote my bad query and found exactly what I needed!" |
| **03-Reranking & Hybrid** | Why cosine similarity alone is not enough | "BM25 caught the keyword match that vectors completely missed!" |
| **04-Recursive Retrieval** | When one retrieval pass is insufficient | "It retrieved, read, realized it needed more, and searched again!" |
| **05-Production RAG** | How to assemble a production-grade pipeline | "Each stage improved quality -- together they transformed the system!" |

---

## Module 1: Chunk Optimization

### Why This Matters

Before you can retrieve anything, you must split documents into chunks. This seemingly trivial step is where most RAG systems silently fail. A chunk split mid-sentence loses meaning. A chunk too large dilutes the signal. A chunk too small loses context.

```mermaid
graph TD
    subgraph "Naive Chunking"
        A1["Document"] --> B1["Split every 500 chars"]
        B1 --> C1["Chunk 1: ...transformer architecture is"]
        B1 --> D1["Chunk 2: 'based on attention mechanisms...'"]
        C1 --> E1["Meaning destroyed at boundary"]
    end

    subgraph "Semantic Chunking"
        A2["Document"] --> B2["Split on sentence boundaries"]
        B2 --> C2["Chunk 1: Complete sentence about transformers"]
        B2 --> D2["Chunk 2: Complete sentence about attention"]
        C2 --> E2["Meaning preserved"]
    end

    style E1 fill:#ffcdd2
    style E2 fill:#c8e6c9
```

### The Problem: Chunks That Break Meaning

| Chunk Strategy | What Happens | Result |
|----------------|-------------|--------|
| Fixed 500 chars | Splits mid-sentence | Lost meaning, bad retrieval |
| Fixed 1000 chars | Too much noise per chunk | Diluted relevance |
| By paragraph | Uneven sizes | Inconsistent retrieval |

### The Solution: Semantic and Hierarchical Chunking

Split on natural boundaries (sentences, paragraphs), and maintain parent-child relationships so you retrieve with small chunks but generate with full context.

### Files

- `naive_chunking.py` -- Fixed-size chunks that destroy meaning
- `semantic_chunking.py` -- Sentence-boundary-aware chunking
- `hierarchical_chunks.py` -- Parent-child chunk relationships
- `results/chunk_comparison.md` -- Analysis of chunk strategies

---

## Module 2: Query Engineering

### Why This Matters

Users write terrible queries. "How does that thing work?" is a real query that a RAG system must handle. Naive RAG embeds this verbatim and retrieves garbage. Advanced RAG rewrites the query first.

```mermaid
graph TD
    subgraph "Naive Query"
        A1["'how does that thing work?'"] --> B1["Embed verbatim"]
        B1 --> C1["Irrelevant results"]
    end

    subgraph "Query Rewriting"
        A2["'how does that thing work?'"] --> B2["LLM rewrites query"]
        B2 --> C2["'How does the transformer<br/>attention mechanism work?'"]
        C2 --> D2["Embed rewritten query"]
        D2 --> E2["Relevant results"]
    end

    style C1 fill:#ffcdd2
    style E2 fill:#c8e6c9
    style B2 fill:#e1f5fe
```

### Query Transformation Strategies

| Strategy | How It Works | Best For |
|----------|-------------|----------|
| **Query Rewriting** | LLM clarifies and expands the query | Vague or ambiguous queries |
| **HyDE** | Generate a hypothetical answer, embed that | Technical or domain-specific queries |
| **Multi-Query** | Generate 3-5 variations, merge results | Broad or exploratory queries |

### Files

- `naive_query.py` -- Pass user query verbatim, get poor results
- `query_rewriting.py` -- LLM-powered query rewriting
- `hyde.py` -- Hypothetical Document Embeddings
- `multi_query.py` -- Multiple query variations with merged results
- `results/query_comparison.md` -- Strategy comparison

---

## Module 3: Reranking & Hybrid Search

### Why This Matters

Cosine similarity between embeddings is a blunt instrument. It misses keyword-exact matches and rewards superficial semantic similarity. A document about "bank robbery" and "river bank" both match "bank" in vector space. Reranking and hybrid search fix this.

```mermaid
graph TD
    A["User Query"] --> B["Vector Search"]
    A --> C["BM25 Keyword Search"]
    B --> D["Semantic Matches"]
    C --> E["Keyword Matches"]
    D --> F["Reciprocal Rank Fusion"]
    E --> F
    F --> G["Cross-Encoder Reranking"]
    G --> H["Final Ranked Results"]

    style B fill:#e1f5fe
    style C fill:#e1f5fe
    style F fill:#c8e6c9
    style G fill:#c8e6c9
```

### Ranking Strategies

| Strategy | Strength | Weakness |
|----------|----------|----------|
| **Cosine Similarity** | Captures semantic meaning | Misses exact keyword matches |
| **BM25** | Precise keyword matching | Misses synonyms and paraphrases |
| **Cross-Encoder** | Deep relevance scoring | Slow (pairwise comparison) |
| **RRF** | Combines multiple signals | Requires multiple retrieval passes |

### Files

- `naive_topk.py` -- Cosine similarity top-k with false positives
- `cross_encoder_rerank.py` -- Cross-encoder reranking
- `hybrid_search.py` -- BM25 + vector search combined
- `reciprocal_rank_fusion.py` -- RRF formula for merging rankings
- `results/ranking_analysis.md` -- Ranking strategy analysis

---

## Module 4: Recursive Retrieval

### Why This Matters

Some questions cannot be answered with a single retrieval pass. "Compare the economic policies of countries X and Y" requires finding information about X, then Y, then comparing. Single-pass RAG retrieves a jumble of both.

```mermaid
graph TD
    A["Complex Query"] --> B["First Retrieval"]
    B --> C{"Sufficient?"}
    C -->|"No"| D["Generate Follow-up Query"]
    D --> E["Second Retrieval"]
    E --> F{"Sufficient?"}
    F -->|"No"| G["Generate Another Query"]
    G --> H["Third Retrieval"]
    F -->|"Yes"| I["Generate Answer"]
    C -->|"Yes"| I
    H --> I

    style D fill:#e1f5fe
    style G fill:#e1f5fe
    style I fill:#c8e6c9
```

### Retrieval Depth Strategies

| Strategy | Passes | When To Use |
|----------|--------|-------------|
| **Single Pass** | 1 | Simple factual queries |
| **Iterative** | 2-3 | Multi-hop reasoning |
| **Self-RAG** | Dynamic | Agent decides when to retrieve |

### Files

- `single_pass.py` -- One retrieval, one answer
- `iterative_retrieval.py` -- Retrieve, read, re-query loop
- `self_rag.py` -- Agent decides whether and when to retrieve
- `results/retrieval_depth_analysis.md` -- Depth vs. quality analysis

---

## Module 5: Production RAG Pipeline

### Why This Matters

Each technique in isolation improves RAG. Combined in the right order, they transform it. This module assembles a production-grade pipeline and measures each stage's contribution.

```mermaid
graph LR
    A["Document"] --> B["Semantic Chunking"]
    B --> C["Embed + Store"]
    C --> D["Query Rewriting"]
    D --> E["Hybrid Retrieval"]
    E --> F["Reranking"]
    F --> G["Context Assembly"]
    G --> H["LLM Generation"]
    H --> I["Verification"]
    I --> J["Final Answer"]

    style B fill:#e1f5fe
    style D fill:#e1f5fe
    style E fill:#e1f5fe
    style F fill:#c8e6c9
    style I fill:#c8e6c9
```

### Files

- `naive_pipeline.py` -- Minimal embed, search, generate pipeline
- `production_pipeline.py` -- Full multi-stage pipeline
- `rag_eval.py` -- Evaluate faithfulness, relevance, completeness
- `results/pipeline_benchmark.md` -- Stage-by-stage benchmark

---

## Running This Phase

```bash
# Setup
cd phase-10-advanced-rag
pip install -r ../requirements.txt
pip install numpy  # Required for vector operations

# Optional but recommended
pip install sentence-transformers rank-bm25

# Make sure Ollama is running
# Ollama running at OLLAMA_HOST (default http://localhost:11434)

# Run each module in order (naive first, then improved)
cd 01-chunk-optimization && python3 naive_chunking.py && python3 semantic_chunking.py && python3 hierarchical_chunks.py
cd ../02-query-engineering && python3 naive_query.py && python3 query_rewriting.py && python3 hyde.py && python3 multi_query.py
cd ../03-reranking-hybrid && python3 naive_topk.py && python3 cross_encoder_rerank.py && python3 hybrid_search.py && python3 reciprocal_rank_fusion.py
cd ../04-recursive-retrieval && python3 single_pass.py && python3 iterative_retrieval.py && python3 self_rag.py
cd ../05-production-rag && python3 naive_pipeline.py && python3 production_pipeline.py && python3 rag_eval.py
```

---

## Key Takeaways

1. **Chunks are the foundation** -- Semantic boundaries preserve meaning; hierarchical chunks give you precision AND context
2. **Query engineering is underrated** -- Rewriting a user's vague query often matters more than improving the retrieval algorithm
3. **Hybrid beats pure vector** -- BM25 keyword matching catches what embeddings miss; RRF merges signals elegantly
4. **One pass is rarely enough** -- Iterative retrieval and self-RAG handle complex multi-hop questions
5. **Measure each stage** -- Production RAG is a pipeline; measure each stage's contribution independently

---

## Phase 10 Summary

By completing this phase, you can now answer:

| Question | Your Answer |
|----------|-------------|
| Why do fixed-size chunks fail? | They split mid-sentence, destroying meaning and confusing retrieval |
| What is HyDE and when do you use it? | Generate a hypothetical answer, embed it, search with that embedding -- works for domain-specific queries |
| Why combine BM25 with vector search? | Vectors capture semantics but miss exact keywords; BM25 catches what vectors miss |
| What is Reciprocal Rank Fusion? | A formula to merge rankings from multiple retrieval methods: score = sum(1 / (k + rank)) |
| When do you need iterative retrieval? | When answering requires information that spans multiple documents or requires multi-hop reasoning |
| How do you evaluate RAG quality? | Measure faithfulness (grounded in retrieved docs), relevance (docs match the query), completeness (answer is complete) |

---

## What's Next?

With advanced RAG, your agent can now retrieve and reason over large knowledge bases with high fidelity. But what if the model itself needs to learn domain-specific knowledge that retrieval cannot provide?

In **Phase 11: Fine-Tuning**, we'll explore:
- When RAG is not enough and fine-tuning is warranted
- LoRA and parameter-efficient fine-tuning
- Training data curation and quality
- Evaluation of fine-tuned models

> "RAG gives agents access to knowledge. Fine-tuning gives agents expertise."

--> Continue to `../phase-11-fine-tuning/`
