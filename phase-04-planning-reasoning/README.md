# Phase 4: Planning & Reasoning

> *"Action without thought is chaos. Thought without action is paralysis. The agent must balance both."*

## The Story So Far

You've learned:
- **Phase 1**: How LLMs work (tokenization, attention, transformers)
- **Phase 2**: How agents remember (embeddings, RAG, memory types)
- **Phase 3**: How agents act (tools, error handling, chaining)

**Now**: How agents **think** before they act.

---

## Why Planning Matters

In Phase 3, we saw tools chain together to accomplish tasks. But we relied on the LLM to figure out the right sequence implicitly. For complex tasks, this breaks down:

```
Task: "Build me a web scraper that extracts product prices,
       stores them in a database, and alerts me when prices drop"

Naive approach: Start coding immediately → miss requirements → backtrack → chaos

Planning approach:
1. Clarify requirements (what products? what database? how to alert?)
2. Break into subtasks (scraper, storage, comparison, alerting)
3. Identify dependencies (can't alert without comparison logic)
4. Execute systematically
5. Verify each step
```

**Planning is what separates a tool-using chatbot from a true agent.**

---

## What You'll Learn

### Module 1: Reasoning Patterns
How to make LLMs think step-by-step

```
phase-04-planning-reasoning/
├── 01-reasoning-patterns/
│   ├── direct_answer.py        # Baseline: answer immediately
│   ├── chain_of_thought.py     # Step-by-step reasoning
│   ├── self_consistency.py     # Multiple paths, vote on answer
│   └── tree_of_thought.py      # Explore, evaluate, backtrack
```

### Module 2: Planning Strategies
How to decompose complex goals

```
├── 02-planning/
│   ├── no_plan.py              # Watch the agent wander
│   ├── goal_decomposition.py   # Break into subtasks
│   ├── plan_and_execute.py     # ReAct pattern implementation
│   └── hierarchical_planning.py # Plans within plans
```

### Module 3: Self-Reflection
How agents learn from mistakes

```
├── 03-self-reflection/
│   ├── no_reflection.py        # Repeats same mistakes
│   ├── basic_reflection.py     # "Did that work?"
│   └── reflexion.py            # Learn and improve across attempts
```

### Module 4: Frameworks
How LangChain and LangGraph implement these patterns

```
├── 04-frameworks/
│   ├── langchain_basics.py     # LangChain chains and agents
│   ├── langgraph_intro.py      # Stateful agent graphs
│   ├── react_agent.py          # ReAct with LangGraph
│   └── under_the_hood.md       # What frameworks actually do
```

---

## The Key Patterns

### 1. Chain-of-Thought (CoT)
```
Question: "If a train travels 120 miles in 2 hours,
           then 180 miles in 3 hours, what's the average speed?"

Direct: "60 mph" (often wrong)

Chain-of-Thought:
"Let me think step by step:
1. Total distance = 120 + 180 = 300 miles
2. Total time = 2 + 3 = 5 hours
3. Average speed = 300 / 5 = 60 mph"
```

### 2. ReAct (Reason + Act)
```
Task: "Find the population of the capital of France"

Thought: I need to find the capital of France first
Action: search("capital of France")
Observation: Paris is the capital of France

Thought: Now I need the population of Paris
Action: search("population of Paris")
Observation: Paris has a population of about 2.1 million

Thought: I have the answer
Answer: The population of Paris, capital of France, is about 2.1 million
```

### 3. Plan-and-Execute
```
Task: "Create a data analysis report on sales trends"

Planning Phase:
1. Load and validate data
2. Calculate key metrics (total, average, growth)
3. Identify trends and anomalies
4. Generate visualizations
5. Write summary

Execution Phase:
[Execute each step, verify, adjust if needed]
```

### 4. Reflexion
```
Attempt 1: Code has bug → fails test
Reflection: "I forgot to handle empty input"

Attempt 2: Fixed bug → passes test
Reflection: "Edge cases matter, check inputs first"

Memory: Store lesson for future tasks
```

---

## Framework Philosophy

We use frameworks (LangChain, LangGraph) but **always explain what's happening underneath**:

```python
# What you write with LangChain:
chain = prompt | llm | output_parser

# What actually happens:
# 1. prompt.format(variables) → formatted string
# 2. llm.invoke(formatted_string) → raw response
# 3. output_parser.parse(raw_response) → structured data
```

**Frameworks are shortcuts, not magic.** Understanding the internals makes you a better builder.

---

## Run Order

```bash
cd phase-04-planning-reasoning

# 1. See why reasoning matters
python3 01-reasoning-patterns/direct_answer.py
python3 01-reasoning-patterns/chain_of_thought.py

# 2. See planning in action
python3 02-planning/no_plan.py
python3 02-planning/plan_and_execute.py

# 3. See reflection improve performance
python3 03-self-reflection/reflexion.py

# 4. See frameworks implement these patterns
python3 04-frameworks/langchain_basics.py
python3 04-frameworks/langgraph_intro.py
```

---

## Dependencies

```bash
pip install langchain langchain-community langgraph
```

---

## Bridge from Phase 3

Phase 3 gave us tools. Phase 4 gives us the wisdom to use them well.

| Phase 3 | Phase 4 |
|---------|---------|
| "I can call tools" | "I know WHEN to call tools" |
| Chain tools sequentially | Plan the optimal sequence |
| Execute and hope | Execute, verify, adapt |
| Single attempt | Learn from failures |

---

> *"The measure of an agent is not how many tools it has, but how wisely it wields them."*

**→ Start with `01-reasoning-patterns/direct_answer.py`**
