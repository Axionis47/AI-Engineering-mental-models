# Embeddings: The Math of Meaning

> **Key Insight**: Similar concepts have similar vectors. This simple principle enables semantic search, memory retrieval, and RAG.

## The Story Continues

You've seen that context windows are limited (Module 1). The solution is to store information externally and retrieve it when needed.

But how do you find relevant information without exact keyword matches?

**Answer: Embeddings.**

---

## Run It Yourself

```bash
cd phase-02-memory-context/02-embeddings
python3 word2vec_simple.py       # Understand word vectors
python3 sentence_embeddings.py   # Scale to documents
```

---

## The Core Concept

```mermaid
graph LR
    subgraph "Text Space"
        A["The cat sat on the mat"]
        B["A feline rested on the rug"]
        C["Python is a programming language"]
    end

    subgraph "Vector Space"
        D["[0.23, -0.11, 0.45, ...]"]
        E["[0.21, -0.13, 0.42, ...]"]
        F["[-0.31, 0.22, -0.15, ...]"]
    end

    A --> D
    B --> E
    C --> F

    D <-->|"High similarity"| E
    D <-->|"Low similarity"| F
```

## Why Vector Arithmetic Works

### The King-Queen Analogy

```
                    ↑ Royalty
                    │
            queen ● │ ● king
                    │
    ←───────────────┼───────────────→ Gender (M→F)
                    │
            woman ● │ ● man
                    │
                    ↓

king - man + woman = ?

Step 1: king vector       = [royalty=1, male=1]
Step 2: subtract man      = [royalty=1, male=0]  (remove male)
Step 3: add woman         = [royalty=1, female=1]
Result: closest to queen! = [royalty=1, female=1]
```

### Real Results from Running the Code

```
'king' - 'man' + 'woman' = ?
Expected: queen
Top results:
  ✓ queen: 0.847
    princess: 0.632
    woman: 0.521

'paris' - 'france' + 'germany' = ?
Expected: berlin
Top results:
  ✓ berlin: 0.812
    germany: 0.543
```

---

## From Words to Sentences

Word embeddings have a problem: they're context-free.

"bank" (financial) and "bank" (river) have the same vector!

### Sentence Transformers solve this:

```
Sentence: "I deposited money at the bank"
→ Single vector capturing full meaning

Sentence: "The boat is moored at the river bank"
→ Different vector (different meaning of "bank")
```

---

## Semantic Search in Action

### Query: "How do I learn Python?"

```
┌─────────────────────────────────────────────────────────┐
│ Document Store (with embeddings)                        │
├─────────────────────────────────────────────────────────┤
│ [0.45, 0.32, ...] "Python is great for beginners"  ←── HIGH MATCH
│ [0.42, 0.28, ...] "Learning to code opens doors"   ←── GOOD MATCH
│ [0.12, -0.31, ...] "My dog loves fetch"            ←── LOW MATCH
│ [-0.22, 0.15, ...] "The restaurant is nice"        ←── LOW MATCH
└─────────────────────────────────────────────────────────┘

Query embedding: [0.43, 0.35, ...]

Similarities:
  0.92 → "Python is great for beginners"       ← Return this!
  0.78 → "Learning to code opens doors"        ← Return this!
  0.12 → "My dog loves fetch"
  0.08 → "The restaurant is nice"
```

---

## Embedding Models Comparison

| Model | Dimensions | Speed | Quality | Use Case |
|-------|------------|-------|---------|----------|
| **all-MiniLM-L6-v2** | 384 | Fast | Good | General purpose |
| **all-mpnet-base-v2** | 768 | Medium | Better | Higher quality needs |
| **OpenAI text-embedding-3-small** | 1536 | API | Excellent | Production |
| **voyage-2** | 1024 | API | Excellent | Long documents |

---

## Why This Matters for Agents

### Memory Retrieval

```python
# Store a fact
memory_store.add("User's name is Alex", embedding)

# Later, when user asks
query = "What do you know about me?"
relevant = memory_store.search(query, top_k=5)

# Returns: "User's name is Alex" (semantically similar!)
```

### Knowledge Base Search

```python
# Index company documents
for doc in documents:
    index.add(doc, embed(doc))

# Agent can now answer questions about any document
query = "What's our refund policy?"
relevant_docs = index.search(query, top_k=3)
# → Returns refund policy section, even if it doesn't say "refund policy" exactly
```

### Clustering and Organization

```python
# Automatically group similar messages
embeddings = embed_batch(all_messages)
clusters = cluster(embeddings, n_clusters=5)
# → Tech questions, billing questions, general inquiries, etc.
```

---

## Bridge to Next Module

You can now convert text to vectors that capture meaning. But:
- How do you efficiently search millions of vectors?
- How do you build a complete retrieval system?
- How do you integrate this with an LLM?

That's **RAG (Retrieval-Augmented Generation)** — Module 3.

→ Continue to `../03-vector-stores/`

---

> "Embeddings turn fuzzy human language into precise mathematical objects. That precision enables retrieval, clustering, and memory."
