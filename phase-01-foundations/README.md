# Phase 1: Foundations — "What Makes AI Think?"

> **Key Insight**: An LLM is a next-token predictor. Everything else is emergent.

## The Story

Before we build agents that can plan, use tools, and collaborate — we need to understand *what an LLM actually is*. Not the marketing version. The real thing.

This phase takes you from "text goes in, text comes out" to a deep intuition for how transformers process language. By the end, you'll understand why prompt engineering works, why context windows matter, and what "attention" really means.

### The Narrative Arc

```
Module 1: "How does text become numbers?"        → Tokenization
    ↓
Module 2: "How do those numbers relate?"         → Attention
    ↓
Module 3: "What's the full architecture?"        → Transformer
    ↓
Module 4: "How do we use it effectively?"        → Prompting
```

Each module builds on the last. Don't skip ahead — the "aha!" moments come from the progression.

```mermaid
graph TD
    subgraph "The LLM Pipeline"
        A[Raw Text] --> B[Tokenization]
        B --> C[Embeddings]
        C --> D[Attention Layers]
        D --> E[Feed Forward]
        E --> F[Output Probabilities]
        F --> G[Next Token]
        G --> |Loop| C
    end

    style B fill:#ffecb3
    style D fill:#e1f5fe
    style F fill:#c8e6c9
```

## What You'll Build

| Module | What You'll Learn | The "Aha!" Moment |
|--------|-------------------|-------------------|
| **01-Tokenization** | Why we don't process characters | "That's why 'ChatGPT can't count letters!'" |
| **02-Attention** | How models "look at" relevant context | "So *that's* how it knows what 'it' refers to" |
| **03-Transformer** | The architecture behind it all | "100 lines of code can generate Shakespeare" |
| **04-Prompting** | Why prompt structure matters | "Same model, 10x better output with the right prompt" |

## Module 1: Tokenization

### Why This Matters

LLMs don't see text. They see **tokens** — chunks of text converted to numbers. The tokenization strategy fundamentally shapes what the model can and cannot do.

```mermaid
graph LR
    subgraph "Character Level"
        A1["H"] --> A2["e"] --> A3["l"] --> A4["l"] --> A5["o"]
    end

    subgraph "BPE Tokenization"
        B1["Hello"]
    end

    subgraph "Why It Matters"
        C1["5 tokens = 5 processing steps"]
        C2["1 token = 1 processing step"]
    end

    A5 --> C1
    B1 --> C2
```

### The Problem with Naive Approaches

| Approach | Tokens for "Hello World" | Problem |
|----------|--------------------------|---------|
| Character | 11 tokens | Exploding context, no word meaning |
| Word | 2 tokens | Can't handle typos, new words |
| **BPE** | 2-3 tokens | Balances vocabulary and flexibility |

### Files

- `naive_tokenizer.py` — Character-level tokenization (see why it fails)
- `bpe_tokenizer.py` — Byte-Pair Encoding from scratch
- `results/comparison.md` — Side-by-side analysis with diagrams

---

## Module 2: Attention

### Why This Matters

Before attention, models processed text sequentially — each word only "knew" about words that came before it. Attention lets every word look at every other word simultaneously.

```mermaid
graph TD
    subgraph "Without Attention (RNN)"
        R1[The] --> R2[cat]
        R2 --> R3[sat]
        R3 --> R4[on]
        R4 --> R5[the]
        R5 --> R6[mat]
    end

    subgraph "With Attention"
        A1[The] <--> A2[cat]
        A1 <--> A3[sat]
        A2 <--> A3
        A2 <--> A6[mat]
        A3 <--> A4[on]
        A4 <--> A5[the]
        A5 <--> A6
    end
```

### The Attention Formula

```
Attention(Q, K, V) = softmax(QK^T / √d_k) V
```

Don't worry about the math yet. What matters:
- **Q (Query)**: "What am I looking for?"
- **K (Key)**: "What do I contain?"
- **V (Value)**: "What information should I return?"

### Files

- `no_attention.py` — Simple RNN baseline (watch it struggle)
- `self_attention.py` — Attention mechanism from scratch
- `results/visualization.md` — Attention heatmaps showing what the model "looks at"

---

## Module 3: Transformer Block

### Why This Matters

The Transformer is the architecture behind GPT, Claude, and every modern LLM. Understanding it demystifies "AI magic."

```mermaid
graph TD
    subgraph "One Transformer Block"
        A[Input Embeddings] --> B[Multi-Head Attention]
        B --> C[Add & Normalize]
        A --> C
        C --> D[Feed Forward Network]
        D --> E[Add & Normalize]
        C --> E
        E --> F[Output]
    end

    subgraph "Full Transformer"
        G[Block 1] --> H[Block 2] --> I[Block 3] --> J[... Block N]
    end
```

### Key Components

| Component | Purpose | Intuition |
|-----------|---------|-----------|
| **Multi-Head Attention** | Look at input from multiple perspectives | Different heads learn different patterns |
| **Feed Forward** | Process each position independently | Transform representations |
| **Layer Norm** | Stabilize training | Keep values in reasonable ranges |
| **Residual Connections** | Enable deep networks | "Skip connections" prevent vanishing gradients |

### Files

- `minimal_transformer.py` — Complete transformer in ~100 lines
- `train_shakespeare.py` — Train it to generate Shakespeare
- `results/training_log.md` — Watch the model learn

---

## Module 4: Prompting

### Why This Matters

The same model can be brilliant or useless depending on how you prompt it. This isn't "prompt hacking" — it's understanding how the model processes instructions.

```mermaid
graph TD
    subgraph "Zero-Shot"
        A1[Question] --> A2[Answer]
    end

    subgraph "Few-Shot"
        B1[Example 1] --> B2[Example 2]
        B2 --> B3[Question]
        B3 --> B4[Answer]
    end

    subgraph "Chain of Thought"
        C1[Question] --> C2[Step 1]
        C2 --> C3[Step 2]
        C3 --> C4[Step 3]
        C4 --> C5[Answer]
    end
```

### Prompting Strategies Comparison

| Strategy | Best For | Limitation |
|----------|----------|------------|
| **Zero-Shot** | Simple, well-defined tasks | Struggles with complex reasoning |
| **Few-Shot** | Pattern matching, format control | Uses context window for examples |
| **Chain of Thought** | Multi-step reasoning | Slower, more tokens |

### Files

- `zero_shot.py` — Direct question answering
- `few_shot.py` — Learning from examples
- `chain_of_thought.py` — Step-by-step reasoning
- `results/comparison.md` — Same questions, different strategies, dramatic differences

---

## Running This Phase

```bash
# Setup
cd phase-01-foundations
pip install -r ../requirements.txt

# Make sure your API key is set
Ollama running at OLLAMA_HOST (default http://localhost:11434)

# Run each module in order
cd 01-tokenization && python naive_tokenizer.py && python bpe_tokenizer.py
cd ../02-attention && python no_attention.py && python self_attention.py
cd ../03-transformer-block && python minimal_transformer.py && python train_shakespeare.py
cd ../04-prompting && python zero_shot.py && python few_shot.py && python chain_of_thought.py
```

---

## Key Takeaways

1. **Tokenization shapes capability** — The model can only reason about tokens it sees
2. **Attention enables understanding** — Without it, models can't connect distant concepts
3. **Transformers are simple** — The architecture is elegant, the scale creates intelligence
4. **Prompts are programs** — Different prompts activate different model capabilities

---

## Phase 1 Summary

By completing this phase, you can now answer:

| Question | Your Answer |
|----------|-------------|
| Why can't ChatGPT count letters in "strawberry"? | Because "strawberry" is tokenized as ["straw", "berry"] — it never sees individual letters |
| Why do long conversations "forget" earlier context? | Attention has O(n²) complexity; context windows are limited |
| Why does "let's think step by step" improve answers? | CoT creates "working memory" in the context for intermediate results |
| What's the difference between GPT-2 and GPT-4? | Same architecture, different scale (768 dims → 12K+ dims) |

---

## What's Next?

With these foundations, you understand *what* an LLM is. But an LLM alone is stateless — it forgets everything between API calls.

In **Phase 2: Memory & Context**, we'll explore *how to make it remember* — the crucial step toward building agents that can:
- Maintain conversation history
- Retrieve relevant information (RAG)
- Learn from past interactions

> "An LLM without memory is just an expensive autocomplete. Memory is what makes it an agent."

→ Continue to `../phase-02-memory-context/`
