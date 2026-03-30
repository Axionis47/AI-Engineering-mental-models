# Context Limits: The Forgetting Problem

> **Key Insight**: LLMs don't forget — they never knew. Information outside the context window simply doesn't exist to the model.

## The Story So Far

You've learned what an LLM is (Phase 1). Now you're seeing its fundamental limitation: **statelessness**.

Every API call is independent. The model processes only what's in the current context window. Everything else might as well not exist.

---

## Run It Yourself

```bash
cd phase-02-memory-context/01-context-limits
python3 naive_conversation.py   # Watch memory overflow
python3 sliding_window.py       # See basic mitigation
```

---

## Visualizing the Problem

### Naive Approach: Keep Everything

```
Message 1:  [User: My name is Alex]              ← Eventually pushed out
Message 2:  [Assistant: Nice to meet you Alex]   ← Eventually pushed out
Message 3:  [User: My password is xyz123]        ← Eventually pushed out
...
Message 50: [User: What's my password?]
Message 51: [Assistant: I don't have that information]  ← FORGOT!

┌──────────────────────────────────────────────┐
│           Context Window (4096 tokens)        │
│  ┌────────────────────────────────────────┐  │
│  │ Messages 35-51 fit in window          │  │
│  │ Messages 1-34 are GONE                │  │
│  └────────────────────────────────────────┘  │
└──────────────────────────────────────────────┘
```

### Sliding Window: Keep Last N

```
Window size: 5 message pairs

Turn 1:  [1] ← In window
Turn 2:  [1,2] ← In window
Turn 3:  [1,2,3] ← In window
Turn 4:  [1,2,3,4] ← In window
Turn 5:  [1,2,3,4,5] ← In window (FULL)
Turn 6:  [2,3,4,5,6] ← Message 1 DROPPED
Turn 7:  [3,4,5,6,7] ← Message 2 DROPPED

Important info in Message 1? Too bad.
```

---

## The Experiment Results

When we ran `naive_conversation.py`:

```
PHASE 1: Establish Facts
- Told model: "My name is Alex"
- Told model: "My dog is Max (golden retriever)"
- Told model: "Secret code word is 'pineapple'"

PHASE 2: Fill Context
- Asked 10 technical questions
- Each response ~300 tokens
- Total: ~4000 tokens added

PHASE 3: Test Recall
- "What's my name?"           → ❌ or ✅ (depends on context size)
- "What's my dog's name?"     → ❌ (likely forgotten)
- "What's my secret code?"    → ❌ (likely forgotten)
```

### Recall Rate vs Context Fill

```mermaid
graph LR
    A[0% filled] -->|"100% recall"| B[25% filled]
    B -->|"100% recall"| C[50% filled]
    C -->|"~80% recall"| D[75% filled]
    D -->|"~40% recall"| E[100% filled]
    E -->|"~10% recall"| F[Overflow]
```

---

## Why This Matters for Agents

### Scenario 1: Customer Support Agent

```
User: "I'm John, account #12345, having issues with my order"
... 20 messages of troubleshooting ...
User: "Just bill it to my account"
Agent: "I don't have your account number. Could you provide it?"

→ User already gave it! But it's outside the context window.
```

### Scenario 2: Coding Assistant

```
User: "We're using React 18 with TypeScript, strict mode enabled"
... 15 messages of coding help ...
User: "Why isn't this working?"
Agent: *gives JavaScript solution instead of TypeScript*

→ Agent "forgot" the TypeScript requirement.
```

### Scenario 3: Research Agent

```
User: "Find papers about X, Y, and Z, then synthesize findings"
Agent: *searches X* "Found 5 papers about X"
Agent: *searches Y* "Found 3 papers about Y"
Agent: *searches Z* "Found 4 papers about Z"
Agent: "Here's a synthesis based on the Z papers"

→ X and Y papers pushed out of context!
```

---

## The Solution Preview

```mermaid
graph TD
    A[User Message] --> B{Context Manager}

    B --> C[Short-term Memory<br/>Recent messages]
    B --> D[Long-term Memory<br/>Vector store]
    B --> E[Episodic Memory<br/>Past interactions]

    C --> F[Assemble Context]
    D --> F
    E --> F

    F --> G[LLM]
    G --> H[Response]

    H --> |Store| D
    H --> |Log| E

    style B fill:#c8e6c9
```

### Memory Layers

| Layer | What it stores | How it helps |
|-------|----------------|--------------|
| **Short-term** | Last N messages | Immediate conversation flow |
| **Long-term** | Important facts | "User's name is Alex" persists |
| **Episodic** | Past interactions | "Last week user asked about X" |
| **Working** | Current task | "Currently helping with Y" |

---

## Bridge to Next Module

You've seen the problem: **limited context causes forgetting**.

The solution starts with being able to represent information as **vectors** — numbers that capture meaning. This allows us to:

1. Store unlimited information outside the context
2. Search by meaning (not just keywords)
3. Retrieve only what's relevant

That's what **embeddings** enable, and that's Module 2.

→ Continue to `../02-embeddings/`

---

> "The context window is the model's working memory. Everything else needs external storage."
