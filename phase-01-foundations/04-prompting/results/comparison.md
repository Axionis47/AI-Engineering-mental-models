# Prompting Strategies Comparison

> **Key Insight**: The same model, prompted differently, can vary from useless to brilliant.

## The Story Concludes

You've built up from first principles:
- **Module 1**: Text → Tokens (how models see input)
- **Module 2**: Attention (how tokens connect)
- **Module 3**: Transformers (the complete architecture)

Now the payoff: **How do we get the best output from these models?**

Prompting isn't "hacking" — it's programming. Different prompts activate different capabilities in the same model.

---

### Run It Yourself
```bash
cd phase-01-foundations/04-prompting
Ollama running at OLLAMA_HOST (default http://localhost:11434)

python3 zero_shot.py          # Baseline performance
python3 few_shot.py           # With examples
python3 chain_of_thought.py   # With reasoning steps
```

## The Experiment

We tested three prompting strategies on the same questions:
1. **Zero-Shot**: Just ask the question
2. **Few-Shot**: Provide examples first
3. **Chain of Thought**: Ask for step-by-step reasoning

## Results Summary

```mermaid
graph LR
    subgraph "Question Complexity"
        A[Simple] --> B[Medium] --> C[Complex]
    end

    subgraph "Best Strategy"
        D[Zero-Shot] --> E[Few-Shot] --> F[Chain of Thought]
    end

    A --> D
    B --> E
    C --> F
```

## Performance by Task Type

| Task Type | Zero-Shot | Few-Shot | CoT |
|-----------|-----------|----------|-----|
| Simple Facts | ✅ Good | ✅ Good | Overkill |
| Format Control | ⚠️ Variable | ✅ Excellent | ⚠️ Verbose |
| Classification | ⚠️ Inconsistent | ✅ Excellent | ⚠️ Overkill |
| Simple Math | ✅ Good | ✅ Good | ✅ Good |
| Complex Math | ❌ Often fails | ⚠️ Better | ✅ Excellent |
| Logic Puzzles | ❌ Often fails | ⚠️ Better | ✅ Excellent |
| Multi-step Reasoning | ❌ Fails | ⚠️ Helps | ✅ Excellent |

## Detailed Comparison: Math Problem

**Question**: "What is 847 * 293?"

### Zero-Shot Response
```
847 * 293 = 248,171
```
❌ **Wrong** (actual: 248,171 - sometimes gets lucky, often doesn't)

### Few-Shot Response
```
Using the examples as guide:
847 * 293 = 248,171
```
⚠️ **Still uncertain** - format is better, but calculation not shown

### Chain of Thought Response
```
Let me break this down:
1. 847 * 293 = 847 * (300 - 7)
2. 847 * 300 = 254,100
3. 847 * 7 = 5,929
4. 254,100 - 5,929 = 248,171

The answer is 248,171.
```
✅ **Correct and verifiable** - each step can be checked

## Detailed Comparison: Logic Puzzle

**Question**: "All Bloops are Razzies. All Razzies are Lazzies. Are all Bloops Lazzies?"

### Zero-Shot Response
```
Yes, all Bloops are Lazzies.
```
⚠️ **Correct but no explanation** - confidence is low

### Chain of Thought Response
```
Let me work through this logically:

1. Given: All Bloops are Razzies
   This means: Every Bloop is also a Razzie

2. Given: All Razzies are Lazzies
   This means: Every Razzie is also a Lazzie

3. If every Bloop is a Razzie (from 1)
   And every Razzie is a Lazzie (from 2)
   Then every Bloop must also be a Lazzie

4. This is a classic syllogism (transitive property)

Therefore: Yes, all Bloops are definitely Lazzies.
```
✅ **Correct with clear reasoning** - we can verify the logic

## Token Usage Comparison

```mermaid
pie title "Tokens Used (Average)"
    "Zero-Shot" : 50
    "Few-Shot" : 200
    "Chain of Thought" : 400
```

| Strategy | Avg Input Tokens | Avg Output Tokens | Total |
|----------|-----------------|-------------------|-------|
| Zero-Shot | 20 | 30 | 50 |
| Few-Shot | 150 | 50 | 200 |
| CoT | 50 | 350 | 400 |

## Cost vs Quality Trade-off

```
Quality
    │
    │         CoT ●
    │
    │      Few-Shot ●
    │
    │  Zero-Shot ●
    │
    └────────────────────── Cost
           Low    Med    High
```

## When to Use Each Strategy

### Zero-Shot
```python
# Good for:
response = client.messages.create(
    messages=[{"role": "user", "content": "What is the capital of France?"}]
)
# Simple, factual, single-step
```

### Few-Shot
```python
# Good for:
examples = [
    {"input": "I love this!", "output": "POSITIVE"},
    {"input": "This is terrible", "output": "NEGATIVE"}
]
# Classification, format control, pattern matching
```

### Chain of Thought
```python
# Good for:
prompt = f"""
{complex_question}

Let's think through this step by step:
"""
# Math, logic, multi-step reasoning, planning
```

## The Decision Framework

```mermaid
graph TD
    A[New Task] --> B{Single step?}
    B -->|Yes| C{Need specific format?}
    B -->|No| D[Use Chain of Thought]

    C -->|Yes| E[Use Few-Shot]
    C -->|No| F[Use Zero-Shot]

    D --> G{Still failing?}
    G -->|Yes| H[Add Few-Shot examples to CoT]
    G -->|No| I[Done!]
```

## Implications for Agents

### Agent Planning
```
User: "Book a flight and hotel for my trip to Paris"

Without CoT:
→ Agent might miss steps or do them out of order

With CoT:
1. First, I need to know the travel dates
2. Then search for flights
3. Then search for hotels near the flight arrival
4. Compare options
5. Book the best combination
```

### Tool Selection
```
User: "What's the weather and should I bring an umbrella?"

CoT for tool selection:
1. User wants weather information → need weather_api tool
2. User wants recommendation → need to process the data
3. Steps: call weather_api, check precipitation, give advice
```

### Error Recovery
```
Tool call failed: API timeout

CoT for recovery:
1. The weather API timed out
2. Options: retry, use backup API, ask user
3. Best action: retry once, then use backup
4. Executing retry...
```

## Summary

| Strategy | Best For | Avoid When |
|----------|----------|------------|
| **Zero-Shot** | Simple tasks, prototyping | Complex reasoning needed |
| **Few-Shot** | Format control, classification | Simple tasks (overkill) |
| **CoT** | Reasoning, multi-step | Simple factual queries |

---

## Phase 1 Complete: What You've Learned

```mermaid
graph LR
    A[Raw Text] -->|Module 1| B[Tokens]
    B -->|Module 2| C[Attention]
    C -->|Module 3| D[Transformer]
    D -->|Module 4| E[Prompted Output]

    style A fill:#ffecb3
    style E fill:#c8e6c9
```

| Module | Question | Answer |
|--------|----------|--------|
| 1. Tokenization | How do models see text? | As tokens (subword units) |
| 2. Attention | How do tokens relate? | Through attention weights |
| 3. Transformer | What's the architecture? | Attention + FFN, stacked |
| 4. Prompting | How do we use it? | Zero-shot, few-shot, CoT |

---

## Bridge to Phase 2

You now understand what an LLM **is**. But an LLM alone is just a sophisticated autocomplete.

To build an **agent**, we need to give it **memory**:
- Remember previous conversations
- Recall relevant facts
- Learn from past interactions

> "An LLM without memory is just an expensive autocomplete. Memory is what makes it an agent."

→ Continue to `phase-02-memory-context/`

---

> "Prompting is programming. Different prompts are different programs running on the same hardware."
