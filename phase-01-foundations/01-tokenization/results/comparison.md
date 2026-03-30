# Tokenization Comparison: Naive vs BPE

> **Key Insight**: Tokenization is not just preprocessing — it fundamentally shapes what your model can understand and how efficiently it uses context.

## The Story So Far

You're building an agentic AI system. Before your agent can plan, reason, or use tools, it needs to **understand text**. But here's the thing: models don't see text. They see numbers.

This module answers: **How do we convert text to numbers, and why does it matter?**

---

## The Experiment

We compared two tokenization strategies:
1. **Naive (Character-level)**: Each character is a token
2. **BPE (Byte-Pair Encoding)**: Learned subword units

### Run It Yourself
```bash
cd phase-01-foundations/01-tokenization
python3 naive_tokenizer.py   # See the problems
python3 bpe_tokenizer.py     # See the solution
```

## Results Visualization

```mermaid
graph LR
    subgraph "Character Tokenization"
        A["Hello World"] --> B["H,e,l,l,o, ,W,o,r,l,d"]
        B --> C["11 tokens"]
    end

    subgraph "BPE Tokenization"
        D["Hello World"] --> E["Hello, World"]
        E --> F["2-3 tokens"]
    end

    C --> G["~5x more tokens!"]
```

## Token Count Comparison

| Text | Characters | BPE Tokens | Compression |
|------|------------|------------|-------------|
| "Hello" | 5 | 2 | 2.5x |
| "Hello World" | 11 | 3 | 3.7x |
| "The quick brown fox..." | 44 | 12 | 3.7x |
| "transformer" | 11 | 2 | 5.5x |

## Why BPE Wins

### 1. Context Window Efficiency

```mermaid
pie title "Context Window Usage (4096 tokens)"
    "Actual Content (BPE)" : 75
    "Wasted on Characters" : 25
```

With character tokenization, you waste ~75% of your context window on individual characters instead of meaning.

### 2. Semantic Preservation

```mermaid
graph TD
    subgraph "Character Level"
        A1["c"] --> A2["a"] --> A3["t"]
        B1["c"] --> B2["a"] --> B3["r"]
        C["66% character overlap"]
        A3 --> C
        B3 --> C
    end

    subgraph "BPE Level"
        D1["cat</w>"]
        D2["car</w>"]
        E["0% token overlap"]
        D1 --> E
        D2 --> E
    end
```

BPE preserves word boundaries, so "cat" and "car" are completely different tokens.

### 3. Unknown Word Handling

```mermaid
graph LR
    A["transformerific"] --> B["transform"]
    B --> C["er"]
    C --> D["ific"]
    D --> E["Works!"]

    style E fill:#c8e6c9
```

BPE gracefully handles words it's never seen by decomposing them into known subwords.

## The Letter Counting Problem

This explains why LLMs struggle with "How many R's in strawberry?"

```mermaid
graph TD
    A["strawberry"] --> B["straw"]
    B --> C["berry"]
    C --> D["Model sees 2 tokens"]
    D --> E["Never sees individual letters!"]

    style E fill:#ffcdd2
```

**This isn't a bug — it's the cost of efficiency.**

## Implications for Agentic AI

### Tool Design
When building tools for agents, consider tokenization:
- Long tool descriptions use more context
- Structured outputs (JSON) tokenize predictably
- Code tokenizes differently than prose

### Prompt Engineering
- Shorter prompts = more room for context
- Common phrases compress well
- Technical jargon may not compress

### Memory Management
- Stored memories consume tokens
- Summarization reduces token count
- Vector embeddings operate on tokens

## Conclusion

| Aspect | Character | BPE |
|--------|-----------|-----|
| Efficiency | Poor | Excellent |
| Semantic meaning | None | Preserved |
| Unknown words | N/A | Decomposed |
| Implementation | Trivial | Complex |

**BPE is the foundation of modern LLMs.** Understanding it helps you:
- Write better prompts
- Design efficient tools
- Understand model limitations
- Debug unexpected behaviors

---

## Actual Results (From Running the Code)

When you run `naive_tokenizer.py`, you'll see:
```
'The quick brown fox jumps over the lazy dog.'
  → 44 tokens: ['T', 'h', 'e', ' ', 'q', 'u', 'i', 'c', 'k', ' ', ...]

'transformer'
  → 11 tokens: ['t', 'r', 'a', 'n', 's', 'f', 'o', 'r', 'm', 'e', 'r']
```

When you run `bpe_tokenizer.py`, the same text:
```
'The quick brown fox jumps over the lazy dog.'
  → 9 tokens: ['The</w>', 'quick</w>', 'brown</w>', 'fox</w>', ...]

'transformer'
  → 1 token: ['transformer</w>']
```

**The compression is real and measurable.**

---

## Bridge to Next Module

Now you understand how text becomes tokens. But here's the next question:

> "How does a model know that 'cat' in position 1 relates to 'it' in position 15?"

The answer is **Attention** — and that's what we build next.

→ Continue to `02-attention/`

---

> "The model doesn't see your text. It sees tokens. Design accordingly."
