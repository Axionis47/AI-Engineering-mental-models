# Phase 2: Memory & Context — "How Do Agents Remember?"

> **Key Insight**: Memory is what separates a chatbot from an agent.

## The Story

In Phase 1, you learned what an LLM **is** — a next-token predictor built on tokenization, attention, and transformers. But here's the problem:

**LLMs are stateless.**

Every API call starts fresh. The model doesn't remember your previous conversation, your preferences, or what it told you five minutes ago. Without memory, it's just an expensive autocomplete.

This phase transforms a stateless LLM into a **stateful agent** that can:
- Remember conversation history
- Retrieve relevant information from large knowledge bases
- Learn from past interactions

```mermaid
graph LR
    subgraph "Without Memory"
        A1[User] --> B1[LLM]
        B1 --> C1[Response]
        A2[User] --> B2[LLM]
        B2 --> C2[Response]
        B1 -.- |"No connection"| B2
    end

    subgraph "With Memory"
        D1[User] --> E1[Memory Layer]
        E1 --> F1[LLM + Context]
        F1 --> G1[Response]
        G1 --> E1
        D2[User] --> E1
    end

    style E1 fill:#c8e6c9
```

### The Narrative Arc

```
Module 1: "Why do models forget?"              → Context Limits
    ↓
Module 2: "How do we represent meaning?"       → Embeddings
    ↓
Module 3: "How do we find relevant info?"      → Vector Stores & RAG
    ↓
Module 4: "How do we build agent memory?"      → Memory Types
```

---

## What You'll Build

| Module | What You'll Learn | The "Aha!" Moment |
|--------|-------------------|-------------------|
| **01-Context Limits** | Why conversations break down | "So THAT'S why it forgot my instructions!" |
| **02-Embeddings** | How meaning becomes math | "King - Man + Woman = Queen" actually works! |
| **03-Vector Stores** | How to search by meaning | "It found the answer even though I used different words!" |
| **04-Memory Types** | Building complete agent memory | "Now it remembers everything relevant!" |

---

## Module 1: Context Limits

### Why This Matters

Every LLM has a **context window** — the maximum number of tokens it can process at once. When your conversation exceeds this limit, information gets lost.

```mermaid
graph TD
    subgraph "Context Window (4096 tokens)"
        A[System Prompt: 500 tokens]
        B[Conversation History: 3000 tokens]
        C[User Message: 400 tokens]
        D[Remaining: 196 tokens!]
    end

    E[New message arrives...] --> F{Fits in window?}
    F -->|No| G[Something gets dropped!]
    F -->|Yes| H[Process normally]

    style G fill:#ffcdd2
```

### The Problem

| Approach | What Happens | Problem |
|----------|--------------|---------|
| Naive | Keep all history | Exceeds context window |
| Truncate old | Drop early messages | Loses important instructions |
| Sliding window | Keep last N messages | Forgets earlier context |
| **Smart memory** | Summarize + retrieve | Best of both worlds |

### Files

- `naive_conversation.py` — Watch a conversation break at context limits
- `sliding_window.py` — See how simple truncation loses information
- `results/forgetting_demo.md` — Visualized memory loss

---

## Module 2: Embeddings

### Why This Matters

To build memory, we need to represent text as **numbers** that capture **meaning**. Not just any numbers — vectors where similar concepts are close together.

```mermaid
graph LR
    subgraph "Embedding Space"
        A[king] --> |"- man + woman"| B[queen]
        C[Paris] --> |"- France + Germany"| D[Berlin]
        E[cat] --> |"similar"| F[dog]
    end
```

### The Magic

| Operation | Result | Why It Works |
|-----------|--------|--------------|
| king - man + woman | ≈ queen | Gender relationship captured |
| Paris - France + Italy | ≈ Rome | Capital relationship captured |
| similarity(cat, dog) | High | Semantic similarity captured |

### Files

- `word2vec_simple.py` — Build intuition for word vectors
- `sentence_embeddings.py` — Embed entire documents
- `results/similarity_demo.md` — Interactive similarity explorer

---

## Module 3: Vector Stores & RAG

### Why This Matters

With embeddings, we can now **search by meaning** instead of keywords. This is the foundation of RAG (Retrieval-Augmented Generation).

```mermaid
graph TD
    A[User Question] --> B[Embed Question]
    B --> C[Search Vector Store]
    C --> D[Find Similar Documents]
    D --> E[Add to Context]
    E --> F[LLM Generates Answer]

    G[(Vector Store<br/>1000s of documents)] --> C

    style G fill:#e1f5fe
```

### RAG vs Fine-tuning

| Approach | Pros | Cons |
|----------|------|------|
| **RAG** | No training, always current, traceable | Retrieval can fail, adds latency |
| **Fine-tuning** | Fast inference, no retrieval | Expensive, outdated, hard to update |

### Files

- `naive_search.py` — O(n) linear search (see why it's slow)
- `faiss_intro.py` — Fast approximate nearest neighbor search
- `rag_minimal.py` — Complete RAG system in 50 lines
- `results/rag_demo.md` — RAG answering questions about your documents

---

## Module 4: Memory Types

### Why This Matters

Real agents need different types of memory for different purposes — just like humans have short-term and long-term memory.

```mermaid
graph TD
    subgraph "Agent Memory Architecture"
        A[User Input] --> B[Short-term Memory]
        B --> C[Working Memory]
        C --> D[LLM Processing]

        E[Long-term Memory<br/>Vector Store] --> C
        F[Episodic Memory<br/>Past Interactions] --> C

        D --> G[Response]
        G --> B
        G --> E
        G --> F
    end

    style B fill:#fff9c4
    style E fill:#c8e6c9
    style F fill:#e1f5fe
```

### Memory Types

| Type | Purpose | Implementation |
|------|---------|----------------|
| **Short-term** | Current conversation | Token buffer |
| **Long-term** | Facts and knowledge | Vector store |
| **Episodic** | Past interactions | Structured logs |
| **Working** | Current task state | Context assembly |

### Files

- `short_term.py` — Conversation buffer with summarization
- `long_term.py` — Persistent vector store memory
- `episodic.py` — Event-based interaction memory
- `unified_memory.py` — Combine all three into one system
- `results/memory_architecture.md` — Complete memory system diagram

---

## Running This Phase

```bash
# Setup
cd phase-02-memory-context
pip install -r ../requirements.txt

# Make sure your API key is set
Ollama running at OLLAMA_HOST (default http://localhost:11434)

# Run each module in order
cd 01-context-limits && python3 naive_conversation.py && python3 sliding_window.py
cd ../02-embeddings && python3 word2vec_simple.py && python3 sentence_embeddings.py
cd ../03-vector-stores && python3 naive_search.py && python3 faiss_intro.py && python3 rag_minimal.py
cd ../04-memory-types && python3 short_term.py && python3 long_term.py && python3 unified_memory.py
```

---

## Key Takeaways

1. **Context windows are finite** — You can't just stuff everything in
2. **Embeddings capture meaning** — Similar concepts have similar vectors
3. **Vector search enables RAG** — Find relevant info without exact matches
4. **Memory types serve different needs** — Short-term, long-term, episodic

---

## Phase 2 Summary

By completing this phase, you can now answer:

| Question | Your Answer |
|----------|-------------|
| Why does the model forget my earlier instructions? | Context window overflow — early tokens get dropped |
| How does semantic search work? | Embed query and documents, find nearest neighbors |
| What's RAG and why use it? | Retrieval-Augmented Generation — inject relevant docs into context |
| How do agents maintain memory across sessions? | Persist embeddings in vector stores, reload on startup |

---

## What's Next?

With memory, your agent can now remember. But it's still passive — it only responds to questions.

In **Phase 3: Tool Use**, we'll give the agent the ability to **act** in the world:
- Call APIs
- Execute code
- Search the web
- Interact with databases

> "Memory makes an agent stateful. Tools make an agent useful."

→ Continue to `../phase-03-tool-use/`
