# Function Calling: No Tools vs With Tools

> **Key Insight**: Tools don't make LLMs smarter. They make LLMs *grounded*.

## The Story So Far

You've learned:
- **Phase 1**: How LLMs work (tokenization, attention, generation)
- **Phase 2**: How memory extends LLM capabilities
- **This Module**: How tools let LLMs ACT in the world

---

## Run It Yourself

```bash
cd phase-03-tool-use/01-function-calling
Ollama running at OLLAMA_HOST (default http://localhost:11434)

python3 no_tools.py     # See the hallucination
python3 with_tools.py   # See the grounded response
```

---

## The Comparison

### Question: "What is 2847 × 3912?"

**Without Tools:**
```
LLM Response: "2847 × 3912 = 11,142,264"

Actual Answer: 11,137,464
Error: 4,800 off!
```

**With Tools:**
```
[Tool Call] calculator({"expression": "2847 * 3912"})
[Tool Result] {"result": 11137464}

LLM Response: "2847 × 3912 = 11,137,464"

✅ Exactly correct!
```

---

### Question: "What day of the week is it today?"

**Without Tools:**
```
LLM Response: "I don't have access to real-time information,
but you can check your calendar or device."

❌ Can't answer!
```

**With Tools:**
```
[Tool Call] get_current_datetime({})
[Tool Result] {"day_of_week": "Tuesday", "date": "2024-01-15"}

LLM Response: "Today is Tuesday, January 15th, 2024."

✅ Accurate real-time answer!
```

---

## Why This Matters

### The Hallucination Problem

LLMs are trained to **predict the next token**, not to **be accurate**.

When asked "What is 2847 × 3912?":
1. LLM sees the pattern: `number × number = number`
2. LLM generates a plausible-looking number
3. It's confident, but it's WRONG

### The Tool Solution

With tools, the flow changes:
1. LLM recognizes: "This needs calculation"
2. LLM generates: `tool_use(calculator, "2847 * 3912")`
3. System executes: `calculator("2847 * 3912") → 11137464`
4. LLM reports: "The answer is 11,137,464"

**The LLM delegates what it can't do reliably.**

---

## The Agentic Loop

```mermaid
graph TD
    A[User Question] --> B{LLM Decision}
    B -->|Can answer| C[Direct Response]
    B -->|Needs data| D[Generate Tool Call]
    D --> E[Execute Tool]
    E --> F[Tool Result]
    F --> G[LLM Interprets]
    G --> H[Final Response]

    style D fill:#e1f5fe
    style E fill:#fff3e0
    style G fill:#c8e6c9
```

---

## Tool Categories

| Category | Examples | Why Tools Help |
|----------|----------|----------------|
| **Calculation** | Math, statistics | Exact results |
| **Real-time Data** | Weather, stocks | Current information |
| **External Systems** | Databases, APIs | Access to data |
| **Actions** | Send email, create file | Effects in world |
| **Search** | Web, documents | Information retrieval |

---

## What Tools Enable

Without tools, an LLM is:
- A very good autocomplete
- Frozen at training time
- Unable to verify facts
- Can only discuss, not do

With tools, an LLM becomes:
- An agent that can ACT
- Connected to live data
- Able to verify and compute
- A bridge between user intent and system action

---

## Bridge to Next Module

Tools are powerful, but only if designed well.

Bad tool design leads to:
- Wrong tool selection
- Incorrect parameters
- Unreliable behavior

Module 2 shows the difference between bad and good tool schemas.

→ Continue to `../02-tool-design/`

---

> "An LLM without tools is a scholar. An LLM with tools is an agent."
