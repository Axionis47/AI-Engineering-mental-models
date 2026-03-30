# Phase 3: Tool Use — "How Do Agents Act?"

> **Key Insight**: Tools don't make agents smarter. They make agents *grounded*.

## The Story

In Phase 1, you learned what an LLM **is**. In Phase 2, you learned how to give it **memory**. But an agent that only talks is like a consultant who only gives advice — useful, but limited.

This phase transforms your agent from a **talker** into a **doer**:
- Call APIs to get real-time data
- Execute code and see results
- Search the web for information
- Interact with databases and services

```mermaid
graph LR
    subgraph "Without Tools"
        A1[User] --> B1[LLM]
        B1 --> C1[Text Response]
        C1 --> |"Just words"| D1[User reads]
    end

    subgraph "With Tools"
        A2[User] --> B2[LLM]
        B2 --> C2{Tool Call}
        C2 --> D2[External API]
        D2 --> E2[Real Data]
        E2 --> B2
        B2 --> F2[Grounded Response]
    end

    style C2 fill:#c8e6c9
    style E2 fill:#e1f5fe
```

### The Narrative Arc

```
Module 1: "Why do we need tools?"              → Function Calling
    ↓
Module 2: "How do we design good tools?"       → Tool Design
    ↓
Module 3: "What happens when tools fail?"      → Error Handling
    ↓
Module 4: "How do tools work together?"        → Tool Chaining
```

---

## What You'll Build

| Module | What You'll Learn | The "Aha!" Moment |
|--------|-------------------|-------------------|
| **01-Function Calling** | Why tools beat hallucination | "It got the math right because it used a calculator!" |
| **02-Tool Design** | Good vs bad tool schemas | "Clear descriptions = correct tool selection" |
| **03-Error Handling** | Graceful failure and recovery | "It retried and recovered automatically!" |
| **04-Tool Chaining** | Multi-tool workflows | "It searched, read, and summarized in one go!" |

---

## Module 1: Function Calling

### Why This Matters

LLMs are trained on text. They can *describe* how to calculate something, but they can't actually *do* math reliably. Tools bridge this gap.

```mermaid
graph TD
    subgraph "Without Tools"
        A1[What is 2847 × 3912?] --> B1[LLM guesses]
        B1 --> C1["11,137,464 ❌"]
    end

    subgraph "With Tools"
        A2[What is 2847 × 3912?] --> B2[LLM decides to use calculator]
        B2 --> C2[calculator: 2847 × 3912]
        C2 --> D2[Returns: 11,139,864]
        D2 --> E2["11,139,864 ✅"]
    end
```

### The Problem: LLMs Hallucinate Facts

| Question | LLM Answer | Reality |
|----------|-----------|---------|
| "What's the weather in Tokyo?" | "Around 72°F and sunny" | Could be anything |
| "What's AAPL stock price?" | "$178.23" | Changes every second |
| "What's 847 × 293?" | "248,071" | Actually 248,171 |

### The Solution: Ground Responses in Reality

With tools, the LLM:
1. Recognizes it needs external data
2. Calls the appropriate tool
3. Gets real, verified information
4. Responds based on facts

### Files

- `no_tools.py` — Watch the LLM hallucinate
- `with_tools.py` — Same questions, grounded answers
- `results/comparison.md` — Side-by-side accuracy comparison

---

## Module 2: Tool Design

### Why This Matters

A tool is only as good as its description. The LLM decides which tool to use based on the schema you provide. Vague descriptions → wrong tool selection.

```mermaid
graph TD
    subgraph "Bad Tool Design"
        A1["User: Get weather"] --> B1["Tool: do_stuff()"]
        B1 --> C1["LLM: 'What does this do?' 🤷"]
    end

    subgraph "Good Tool Design"
        A2["User: Get weather"] --> B2["Tool: get_weather(city: str)"]
        B2 --> C2["Description: 'Returns current temperature<br/>and conditions for a city'"]
        C2 --> D2["LLM: 'This is exactly what I need!' ✓"]
    end
```

### Tool Schema Principles

| Principle | Bad | Good |
|-----------|-----|------|
| **Clear name** | `do_thing` | `get_current_weather` |
| **Typed parameters** | `data: any` | `city: str, units: "celsius" \| "fahrenheit"` |
| **Helpful description** | "Gets stuff" | "Returns current temperature, humidity, and conditions" |
| **Examples** | None | "Example: get_weather('Tokyo')" |

### Files

- `bad_tools.py` — Vague schemas that confuse the LLM
- `good_tools.py` — Clear schemas that work reliably
- `results/schema_patterns.md` — Best practices for tool design

---

## Module 3: Error Handling

### Why This Matters

Tools fail. APIs timeout. Services go down. A production agent must handle errors gracefully, not crash and burn.

```mermaid
graph TD
    A[Tool Call] --> B{Success?}
    B -->|Yes| C[Use Result]
    B -->|No| D{Retryable?}
    D -->|Yes| E[Exponential Backoff]
    E --> A
    D -->|No| F{Fallback Available?}
    F -->|Yes| G[Try Fallback]
    G --> B
    F -->|No| H[Graceful Degradation]
    H --> I[Inform User]
```

### Error Handling Strategies

| Strategy | When to Use | Example |
|----------|-------------|---------|
| **Retry** | Transient failures | Network timeout → wait and retry |
| **Fallback** | Alternative available | Primary API down → use backup |
| **Degrade** | Partial functionality OK | Can't get weather → omit from response |
| **Escalate** | User decision needed | "I couldn't access X. Should I try Y?" |

### Files

- `naive_execution.py` — Crashes on first error
- `graceful_fallback.py` — Recovers from failures
- `retry_strategies.py` — Exponential backoff implementation
- `results/error_patterns.md` — Error handling decision tree

---

## Module 4: Tool Chaining

### Why This Matters

Real tasks require multiple tools working together. "Research topic X and write a summary" needs: search → read → synthesize.

```mermaid
graph LR
    A[User: Research AI agents] --> B[search_web]
    B --> C[Results: 10 URLs]
    C --> D[read_page: URL 1]
    D --> E[read_page: URL 2]
    E --> F[read_page: URL 3]
    F --> G[synthesize]
    G --> H[Summary for User]

    style B fill:#e1f5fe
    style D fill:#e1f5fe
    style E fill:#e1f5fe
    style F fill:#e1f5fe
    style G fill:#c8e6c9
```

### Chaining Patterns

| Pattern | Description | Example |
|---------|-------------|---------|
| **Sequential** | A → B → C | Search → Read → Summarize |
| **Parallel** | A + B + C → D | Get weather + stocks + news → Report |
| **Conditional** | A → (if X then B else C) | Check cache → (miss: fetch, hit: return) |
| **Iterative** | A → B → A → B → ... | Search → Not enough? → Refine → Search again |

### Files

- `single_tool.py` — One tool per request
- `sequential_chain.py` — Tools in sequence
- `research_agent.py` — Complete multi-tool workflow
- `results/chaining_patterns.md` — When to use each pattern

---

## Running This Phase

```bash
# Setup
cd phase-03-tool-use
pip install -r ../requirements.txt

# Make sure your API key is set
Ollama running at OLLAMA_HOST (default http://localhost:11434)

# Run each module in order
cd 01-function-calling && python3 no_tools.py && python3 with_tools.py
cd ../02-tool-design && python3 bad_tools.py && python3 good_tools.py
cd ../03-error-handling && python3 naive_execution.py && python3 graceful_fallback.py
cd ../04-tool-chaining && python3 single_tool.py && python3 research_agent.py
```

---

## Key Takeaways

1. **Tools ground responses** — Real data beats hallucination
2. **Design matters** — Clear schemas enable correct selection
3. **Failures happen** — Build in retry, fallback, and degradation
4. **Chains unlock power** — Multi-tool workflows solve complex tasks

---

## Phase 3 Summary

By completing this phase, you can now answer:

| Question | Your Answer |
|----------|-------------|
| Why can't LLMs do math reliably? | Training on text doesn't teach computation; tools provide actual calculation |
| How does the LLM choose which tool to use? | Based on tool names and descriptions in the schema |
| What happens when an API times out? | Retry with exponential backoff, then fallback or degrade gracefully |
| How do you chain multiple tools? | Let LLM decide next action based on previous tool results |

---

## What's Next?

With tools, your agent can now **act** in the world. But how does it decide *what* to do and in *what order*?

In **Phase 4: Planning & Reasoning**, we'll explore:
- Chain of Thought for complex decisions
- Tree of Thought for exploring options
- ReAct pattern for interleaved reasoning and acting
- Self-reflection for learning from mistakes

> "Tools make an agent capable. Planning makes an agent intelligent."

→ Continue to `../phase-04-planning-reasoning/`
