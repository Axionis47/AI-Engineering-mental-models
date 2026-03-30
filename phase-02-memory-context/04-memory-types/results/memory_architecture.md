# Memory Architecture: The Complete Picture

> **Key Insight**: Real agents need multiple memory types, each serving a different purpose. The magic is in how they work together.

## The Story Complete

Throughout Phase 2, you've learned:
- **Module 1**: Why memory is necessary (context limits)
- **Module 2**: How to represent meaning (embeddings)
- **Module 3**: How to search by meaning (vector stores, RAG)
- **Module 4**: How to build complete memory (this module)

Now you can build agents that truly remember.

---

## Run It Yourself

```bash
cd phase-02-memory-context/04-memory-types
Ollama running at OLLAMA_HOST (default http://localhost:11434)

python3 short_term.py     # Conversation with summarization
python3 long_term.py      # Persistent facts
python3 unified_memory.py # Everything combined
```

---

## The Unified Architecture

```mermaid
graph TD
    subgraph "Memory Types"
        ST[Short-Term<br/>Recent conversation]
        LT[Long-Term<br/>Facts & knowledge]
        EP[Episodic<br/>Past experiences]
        WM[Working<br/>Current task]
    end

    subgraph "Assembly"
        CA[Context Assembler]
    end

    subgraph "Processing"
        LLM[Language Model]
    end

    ST --> CA
    LT --> CA
    EP --> CA
    WM --> CA
    CA --> LLM
    LLM --> |"Extract facts"| LT
    LLM --> |"Log experience"| EP
    LLM --> |"Update conversation"| ST
```

---

## Memory Type Comparison

| Type | Duration | Storage | Retrieval | Purpose |
|------|----------|---------|-----------|---------|
| **Short-term** | Session | Token buffer + summary | Sequential | Conversation flow |
| **Long-term** | Persistent | Vector database | Semantic search | Facts about user |
| **Episodic** | Persistent | Structured logs | Time/type filter | Past interactions |
| **Working** | Task duration | Key-value store | Direct access | Current context |

---

## How Each Memory Type Helps

### Short-Term Memory
```
User: "As I was saying about the project..."

Without short-term: "What project?"
With short-term: "Ah yes, the machine learning pipeline you mentioned earlier..."
```

### Long-Term Memory
```
Session 1: "My name is Alex, I'm allergic to peanuts"
[Days pass]
Session 47: "Should I add nuts to this recipe?"

Response: "I'd suggest avoiding peanuts since you mentioned being allergic..."
```

### Episodic Memory
```
[Last week: User asked about Python, agent recommended FastAPI]

User: "What did you suggest I use for the web API?"

Response: "Last week I recommended FastAPI for your web API project..."
```

### Working Memory
```
User: "Help me plan a trip to Japan"
Agent: [Sets task: "Trip planning", context: {destination: "Japan"}]

User: "What about hotels?"
Agent: [Knows context is Japan trip, recommends Japanese hotels]
```

---

## Context Assembly Algorithm

```python
def assemble_context(query: str) -> str:
    context_parts = []

    # 1. Long-term: Most persistent, highest priority for identity
    facts = long_term_memory.retrieve(query, top_k=3)
    if facts:
        context_parts.append(format_facts(facts))

    # 2. Episodic: Past relevant experiences
    episodes = episodic_memory.get_relevant(query)
    if episodes:
        context_parts.append(format_episodes(episodes))

    # 3. Short-term: Conversation context
    if conversation_summary:
        context_parts.append(f"Earlier: {conversation_summary}")

    # 4. Working: Current task state
    if current_task:
        context_parts.append(f"Working on: {current_task}")
        context_parts.append(f"Context: {task_context}")

    return "\n\n".join(context_parts)
```

---

## Memory Persistence Strategies

### Short-Term
```python
# In-memory during session
recent_messages = []
summary = None

# On session end: optionally persist to resume later
save_session_state(recent_messages, summary)
```

### Long-Term
```python
# Vector database (persistent)
# Options: FAISS file, Pinecone, Weaviate, Chroma

def store_fact(fact: str):
    embedding = embed(fact)
    vector_db.add(embedding, {"text": fact})
    vector_db.persist()  # Save to disk/cloud
```

### Episodic
```python
# Structured storage (database or file)
# JSON, SQLite, PostgreSQL, MongoDB

def record_episode(event_type: str, details: dict):
    db.insert({
        "type": event_type,
        "details": details,
        "timestamp": datetime.now(),
        "user_id": current_user_id
    })
```

---

## Production Considerations

### 1. Memory Limits

| Memory Type | Typical Limit | Strategy |
|-------------|---------------|----------|
| Short-term | 10-20 messages | Summarize older |
| Long-term | Millions of facts | Prune old/unused |
| Episodic | Thousands of episodes | Archive old |
| Working | 10-20 items | Clear on task end |

### 2. Privacy & Security

```python
# Encrypt sensitive facts
encrypted_fact = encrypt(fact, user_key)
vector_db.add(embed(fact), {"encrypted": encrypted_fact})

# User data isolation
user_memory = MemoryStore(user_id=current_user)

# Forget capability (GDPR compliance)
def forget_user(user_id):
    long_term.delete_all(user_id=user_id)
    episodic.delete_all(user_id=user_id)
```

### 3. Consistency

```python
# Transaction-like updates
with memory.transaction():
    memory.store_fact(fact)
    memory.record_episode(event)
    # Both succeed or both fail
```

---

## Phase 2 Complete: What You've Learned

```mermaid
graph LR
    A[Phase 1<br/>Foundations] --> B[Phase 2<br/>Memory]
    B --> C[Phase 3<br/>Tools]

    style B fill:#c8e6c9
```

| Question | Your Answer |
|----------|-------------|
| Why do agents forget? | Limited context window; need external storage |
| How do we search by meaning? | Embeddings + vector similarity |
| What is RAG? | Retrieve relevant docs, add to context |
| How do agents remember across sessions? | Long-term memory with persistence |
| What memory types do agents need? | Short-term, long-term, episodic, working |

---

## Bridge to Phase 3

With memory, your agent can now **remember**. But it's still just talking.

In **Phase 3: Tool Use**, we'll give it the ability to **act**:
- Call APIs and get real data
- Execute code and see results
- Search the web for information
- Interact with databases

> "Memory makes an agent aware. Tools make an agent capable."

→ Continue to `../../phase-03-tool-use/`

---

> "The best memory system is invisible — the agent just knows what it needs to know, when it needs to know it."
