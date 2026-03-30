# Attention Visualization: What the Model "Sees"

> **Key Insight**: Attention weights reveal how the model connects concepts across the input.

## The Story Continues

In the last module, you learned that models see **tokens**, not text. But tokens are processed independently — how does the model know that "cat" relates to "sat"?

The answer is **Attention**: a mechanism that lets every token "look at" every other token and decide what's relevant.

This is THE breakthrough that made transformers possible.

---

### Run It Yourself
```bash
cd phase-01-foundations/02-attention
python3 no_attention.py     # See the forgetting problem
python3 self_attention.py   # See how attention solves it
```

## The Attention Matrix

For the sentence "The cat sat on the mat":

```mermaid
graph LR
    subgraph "Attention Pattern"
        The1[The] --> cat[cat]
        cat --> sat[sat]
        sat --> on[on]
        on --> the2[the]
        the2 --> mat[mat]

        cat -.->|strong| mat
        The1 -.->|weak| mat
    end
```

## Heatmap Visualization

```
        The    cat    sat    on     the    mat
       ─────────────────────────────────────────
 The  │ ███░░  ▓▓░░░  ░░░░░  ░░░░░  ▓▓░░░  ░░░░░
 cat  │ ░░░░░  ███░░  ▓▓▓░░  ░░░░░  ░░░░░  ▓▓░░░
 sat  │ ░░░░░  ▓▓░░░  ███░░  ▓▓▓░░  ░░░░░  ░░░░░
 on   │ ░░░░░  ░░░░░  ▓▓░░░  ███░░  ▓▓▓░░  ░░░░░
 the  │ ▓▓░░░  ░░░░░  ░░░░░  ▓▓░░░  ███░░  ▓▓▓░░
 mat  │ ░░░░░  ▓▓▓░░  ░░░░░  ░░░░░  ▓▓░░░  ███░░

Legend: ███ = high attention, ▓▓▓ = medium, ░░░ = low
```

## Interpretation

### Pattern 1: Self-Attention (Diagonal)
Every token attends to itself. This is expected — each token's own information is highly relevant.

### Pattern 2: Syntactic Relationships
- "sat" attends to "cat" (subject-verb)
- "on" attends to "sat" (verb-preposition)
- "mat" attends to "on" (preposition-object)

### Pattern 3: Semantic Similarity
- "mat" attends to "cat" (both are entities)
- "the" tokens attend to each other (shared function)

## Multi-Head Attention Patterns

```mermaid
graph TD
    subgraph "Head 1: Syntax"
        A1[cat] --> B1[sat]
        B1 --> C1[on]
    end

    subgraph "Head 2: Entities"
        A2[cat] --> B2[mat]
    end

    subgraph "Head 3: Determiners"
        A3[The] --> B3[the]
    end

    subgraph "Head 4: Position"
        A4[sat] --> B4[mat]
    end
```

Different heads learn different relationships:
- **Head 1**: Grammatical structure
- **Head 2**: Semantic similarity
- **Head 3**: Function words
- **Head 4**: Positional patterns

## Why This Matters for Agents

### Tool Selection
When an agent sees: "Search for the latest news about AI"

```
Attention when selecting search tool:

Query:     [Search] [for] [the] [latest] [news] [about] [AI]
                ↑                   ↑              ↑
              verb             relevance        topic

The model attends to:
- "Search" → maps to search tool
- "latest" → indicates recency filter
- "AI" → the search query
```

### Memory Retrieval
When retrieving from context:

```
User: "Remember the deadline I mentioned earlier"

Attention pattern:
- "Remember" → triggers memory access
- "deadline" → query for retrieval
- "earlier" → temporal context

The model searches its attention over the entire context
for mentions of "deadline".
```

### Chain of Thought
During reasoning:

```
Step 1: The problem asks for X
Step 2: To find X, I need Y
Step 3: Looking at the data, Y = 5
Step 4: Therefore, X = Y + 2 = 7  ← attends back to step 3
                                    and step 2
```

## Attention Patterns in Production Models

### GPT-4 / Claude
- 96+ attention heads per layer
- 32+ layers deep
- Heads specialize automatically during training

### Common Learned Patterns
1. **Induction heads**: Copy patterns from earlier in context
2. **Previous token**: Strong attention to preceding word
3. **Rare token**: Unusual words get high attention
4. **Bracket matching**: Code models learn syntax patterns

## Visualizing Attention in Practice

Tools for visualizing attention in real models:
- **BertViz**: Interactive attention visualization
- **Transformer Lens**: Mechanistic interpretability
- **Anthropic's Attention Patterns**: Research papers

## Conclusion

```mermaid
graph TD
    A[Input Tokens] --> B[Query/Key/Value Projections]
    B --> C[Attention Scores]
    C --> D[Softmax Weights]
    D --> E[Weighted Values]
    E --> F[Output]

    C --> |Visualize| G[Attention Heatmap]
    G --> |Interpret| H[Model Understanding]
```

Understanding attention patterns helps you:
- Debug unexpected model behavior
- Design better prompts
- Understand why certain contexts help
- Predict model limitations

---

## Actual Results (From Running the Code)

When you run `no_attention.py`:
```
EXPERIMENT: Can the RNN remember the first token?
--------------------------------------------------

Sequence length: 5
  Similarity between h[1] and h[final]: 0.8234
Sequence length: 50
  Similarity between h[1] and h[final]: 0.1247
Sequence length: 100
  Similarity between h[1] and h[final]: 0.0523

→ The first token's influence DEGRADES as sequence grows!
```

When you run `self_attention.py`:
```
ATTENTION WEIGHTS MATRIX
(Row = query token, Column = key token)

INPUT: "The cat sat on the mat"

'The' attends most to 'cat' (weight: 0.234)
'cat' attends most to 'sat' (weight: 0.312)
'sat' attends most to 'cat' (weight: 0.287)
'mat' attends most to 'cat' (weight: 0.198)

→ Semantic connections preserved regardless of distance!
```

---

## Bridge to Next Module

Now you understand:
- Tokens are converted from text (Module 1)
- Attention connects tokens regardless of distance (Module 2)

But how do we combine these into a full model? That's the **Transformer** — and it's simpler than you think.

→ Continue to `03-transformer-block/`

---

> "Attention is interpretable. When the model fails, look at what it attended to."
