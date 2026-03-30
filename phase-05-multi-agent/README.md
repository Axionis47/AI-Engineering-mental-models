# Phase 5: Multi-Agent Systems

> *"One agent is a worker. Many agents are an organization."*

## The Story So Far

You've learned:
- **Phase 1**: How LLMs work (the prediction engine)
- **Phase 2**: How agents remember (context and retrieval)
- **Phase 3**: How agents act (tools and grounding)
- **Phase 4**: How agents think (reasoning and planning)

**Now**: How agents **collaborate**.

---

## The Central Question

When should one agent become many?

A single agent can:
- Use multiple tools
- Follow complex reasoning chains
- Reflect and improve

But it struggles when:
- Tasks require **different expertise**
- Work can be **parallelized**
- **Checks and balances** are needed
- The context window **overflows**

Multi-agent systems address all of these.

---

## What's Really Happening Under the Hood

### The "Multi-Agent" Illusion

Here's the secret: **there's only one LLM**. When frameworks like CrewAI say "multiple agents," what's actually happening is:

```python
# What it LOOKS like
researcher = Agent(role="Researcher")
writer = Agent(role="Writer")
crew = Crew(agents=[researcher, writer])

# What's actually HAPPENING
def run_crew(task):
    # Call 1: LLM with researcher persona
    research = llm.invoke("""
        You are a Researcher. Your goal is to find information.
        Task: {task}
    """)

    # Call 2: LLM with writer persona
    article = llm.invoke("""
        You are a Writer. Your goal is to create content.
        Research findings: {research}
        Task: Write an article based on this research.
    """)

    return article
```

**"Agents" are just prompts with different personas.** The magic is in:
1. Role-based prompting (specialization)
2. Information passing (context sharing)
3. Orchestration logic (who does what when)

---

## What You'll Learn

### Module 1: Single vs Multi-Agent
See why and when to split one agent into many

```
01-single-vs-multi/
├── monolithic_agent.py     # One agent does everything
├── specialized_agents.py   # Each agent has a role
└── comparison.md           # When to use which
```

### Module 2: Communication Patterns
How agents share information

```
02-communication/
├── shared_memory.py        # Central knowledge store
├── message_passing.py      # Direct communication
└── blackboard.py           # Publish/subscribe pattern
```

### Module 3: Orchestration
Who decides what happens when

```
03-orchestration/
├── sequential.py           # A → B → C
├── parallel.py             # A, B, C simultaneously
├── hierarchical.py         # Manager → Workers
└── debate.py               # Agents argue to consensus
```

### Module 4: Real Example
A complete research team

```
04-real-example/
├── research_team.py        # Researcher + Analyst + Writer
└── under_the_hood.py       # What's REALLY happening
```

---

## The Patterns

### Pattern 1: Role-Based Specialization

```
┌─────────────────────────────────────────────────────────────┐
│  SINGLE AGENT                                               │
│  "Research quantum computing and write an article"          │
│                                                             │
│  Problems:                                                  │
│  - One massive prompt trying to do everything               │
│  - Context gets muddled                                     │
│  - Hard to debug which part failed                          │
└─────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────┐
│  MULTI-AGENT                                                │
│                                                             │
│  ┌──────────────┐    ┌──────────────┐    ┌──────────────┐  │
│  │  RESEARCHER  │ →  │   ANALYST    │ →  │    WRITER    │  │
│  │  Find facts  │    │  Synthesize  │    │ Create prose │  │
│  └──────────────┘    └──────────────┘    └──────────────┘  │
│                                                             │
│  Benefits:                                                  │
│  - Each role has focused context                            │
│  - Clear responsibilities                                   │
│  - Easy to identify failures                                │
└─────────────────────────────────────────────────────────────┘
```

### Pattern 2: Orchestration Strategies

```
SEQUENTIAL:     A → B → C → Done
                (Assembly line)

PARALLEL:       A ─┬─ Done
                B ─┤
                C ─┘
                (Concurrent work)

HIERARCHICAL:   Manager
                ├── Worker A
                ├── Worker B
                └── Worker C
                (Delegation)

DEBATE:         Agent A ←→ Agent B
                    └─→ Consensus
                (Adversarial refinement)
```

---

## The Under-the-Hood Truth

Every "multi-agent" system is really:

```python
def multi_agent_system(task, agents):
    context = {}

    for agent in agents:
        # Each "agent" is just an LLM call with a different prompt
        prompt = f"""
        ROLE: {agent.role}
        GOAL: {agent.goal}
        CONTEXT FROM PREVIOUS AGENTS: {context}

        YOUR TASK: {agent.task}
        """

        result = llm.invoke(prompt)
        context[agent.name] = result

    return context
```

The framework handles:
- **Prompt construction** (injecting roles)
- **Context passing** (sharing between agents)
- **Orchestration** (deciding order/parallelism)
- **Error handling** (retries, fallbacks)

But the core is always: **LLM calls with different prompts**.

---

## Run Order

```bash
cd phase-05-multi-agent

# 1. See single vs multi-agent tradeoffs
python3 01-single-vs-multi/monolithic_agent.py
python3 01-single-vs-multi/specialized_agents.py

# 2. See communication patterns
python3 02-communication/shared_memory.py

# 3. See orchestration in action
python3 03-orchestration/sequential.py
python3 03-orchestration/hierarchical.py

# 4. See a complete research team
python3 04-real-example/research_team.py
```

---

## The Key Insight

> **Multi-agent is not about multiple AIs. It's about structured prompting and information flow.**

Understanding this lets you:
- Debug systems effectively (it's just prompts!)
- Know when multi-agent helps vs adds complexity
- Build your own orchestration without heavy frameworks

---

**→ Start with `01-single-vs-multi/monolithic_agent.py`**
