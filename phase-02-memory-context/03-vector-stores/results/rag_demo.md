# RAG: Retrieval-Augmented Generation

> **Key Insight**: RAG lets LLMs answer questions using knowledge they weren't trained on, without hallucinating.

## The Story Continues

You've learned:
- **Module 1**: Context windows are limited → we need external storage
- **Module 2**: Embeddings capture meaning → we can search by similarity

Now we combine them: **store documents externally, retrieve what's relevant, augment the prompt**.

This is RAG — and it's how most production AI systems work.

---

## Run It Yourself

```bash
cd phase-02-memory-context/03-vector-stores
Ollama running at OLLAMA_HOST (default http://localhost:11434)

python3 naive_search.py   # See scalability problem
python3 faiss_intro.py    # See the solution
python3 rag_minimal.py    # Complete RAG system
```

---

## The RAG Pipeline

```mermaid
graph TD
    subgraph "Indexing (Once)"
        A[Documents] --> B[Chunking]
        B --> C[Embedding]
        C --> D[(Vector Store)]
    end

    subgraph "Query (Each Request)"
        E[User Question] --> F[Embed Query]
        F --> G{Vector Search}
        D --> G
        G --> H[Top K Docs]
        H --> I[Build Prompt]
        I --> J[LLM]
        J --> K[Answer]
    end

    style D fill:#e1f5fe
    style J fill:#c8e6c9
```

---

## Actual Results

### Query: "How much does the WidgetPro 3000 cost?"

```
Retrieved Documents (by similarity):
1. [0.847] "AcmeCorp's flagship product is the WidgetPro 3000...
           priced at $499 for basic, $999 for enterprise..."

2. [0.654] "AcmeCorp pricing tiers: Free (up to 5 users),
           Basic ($499/year), Professional ($999/year)..."

Augmented Prompt:
┌────────────────────────────────────────────────────────────┐
│ Based on the following context, answer the question.       │
│                                                            │
│ CONTEXT:                                                   │
│ [Retrieved document 1]                                     │
│ [Retrieved document 2]                                     │
│                                                            │
│ QUESTION: How much does the WidgetPro 3000 cost?          │
└────────────────────────────────────────────────────────────┘

LLM Response:
"The WidgetPro 3000 is priced at $499 for the basic version
and $999 for the enterprise version."

✅ Accurate, grounded in documents, no hallucination!
```

---

## RAG vs Traditional LLM

| Aspect | Traditional LLM | RAG |
|--------|----------------|-----|
| Knowledge | Training data only | Training + retrieved docs |
| Freshness | Frozen at training | Always current |
| Accuracy | May hallucinate | Grounded in sources |
| Citations | Cannot cite | Can cite sources |
| Scale | Limited by context | Millions of docs |
| Updates | Requires fine-tuning | Just add documents |

---

## Preventing Hallucination

### Without RAG

```
Q: "What is the CEO's favorite color?"
A: "The CEO's favorite color is blue."  ← HALLUCINATED!
```

### With RAG

```
Q: "What is the CEO's favorite color?"

Retrieved: [No relevant documents found]

A: "I don't have information about the CEO's favorite color
   in my knowledge base."  ← CORRECT BEHAVIOR!
```

---

## Chunking Strategies

How you split documents affects retrieval quality:

```mermaid
graph TD
    subgraph "Chunking Options"
        A[Full Document] --> B[Fixed Size: 500 tokens]
        A --> C[Sentence-based]
        A --> D[Semantic: by topic]
        A --> E[Hybrid: overlap]
    end
```

| Strategy | Pros | Cons |
|----------|------|------|
| **Fixed size** | Simple, predictable | May split mid-sentence |
| **Sentence** | Natural boundaries | Variable sizes |
| **Semantic** | Coherent topics | Complex to implement |
| **Overlapping** | Context preserved | Redundant storage |

**Recommendation**: Start with fixed size (400-500 tokens) with 50-token overlap.

---

## Production Considerations

### 1. Embedding Model Choice

```python
# Fast, good quality (recommended)
model = SentenceTransformer('all-MiniLM-L6-v2')  # 384 dims

# Higher quality, slower
model = SentenceTransformer('all-mpnet-base-v2')  # 768 dims

# Best quality (API-based)
# OpenAI text-embedding-3-small: 1536 dims
# Voyage-2: 1024 dims
```

### 2. Vector Store Selection

| Store | Best For | Managed Option |
|-------|----------|----------------|
| **FAISS** | Self-hosted, high performance | - |
| **Pinecone** | Fully managed, easy setup | Yes |
| **Weaviate** | Hybrid search | Yes |
| **Chroma** | Local development | - |
| **Qdrant** | Production, filtering | Yes |

### 3. Hybrid Search

Combine vector search with keyword search:

```python
# Vector search finds semantically similar
vector_results = vector_search(query, k=10)

# Keyword search finds exact matches
keyword_results = bm25_search(query, k=10)

# Combine and re-rank
final_results = reciprocal_rank_fusion(vector_results, keyword_results)
```

---

## Bridge to Next Module

RAG gives your agent access to external knowledge. But there's more to memory than just retrieving documents:

- **Short-term**: Current conversation context
- **Long-term**: Facts and knowledge (what we built here)
- **Episodic**: Past interactions and experiences
- **Working**: Current task state

Module 4 combines all of these into a complete agent memory system.

→ Continue to `../04-memory-types/`

---

> "RAG is the bridge between an LLM's training knowledge and the real-time information an agent needs."
