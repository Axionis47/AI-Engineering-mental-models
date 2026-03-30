# Under the Hood: What Frameworks Actually Do

> *"The best way to understand a framework is to build what it does from scratch."*

---

## The Framework Landscape

| Framework | Primary Use | Key Abstraction |
|-----------|-------------|-----------------|
| **LangChain** | Chains, RAG, Agents | Runnable sequences |
| **LangGraph** | Stateful agents | Graph-based workflows |
| **CrewAI** | Multi-agent teams | Role-based agents |
| **AutoGen** | Multi-agent chat | Conversational agents |
| **Haystack** | Production RAG | Pipelines |

All of these are implementing the same core patterns we've learned.

---

## Pattern 1: The Chain

### What LangChain Provides
```python
chain = prompt | model | parser
result = chain.invoke({"topic": "AI"})
```

### What It Actually Does
```python
def chain(input_dict):
    # Step 1: Format the prompt
    formatted = prompt_template.format(**input_dict)

    # Step 2: Call the LLM
    response = ollama_client.messages.create(
        model="llama3.2",
        messages=[{"role": "user", "content": formatted}]
    )

    # Step 3: Parse the output
    text = response.content[0].text
    parsed = json.loads(text)  # or whatever parsing

    return parsed
```

### The Insight
The `|` operator is just function composition. There's no magic—it chains `.invoke()` calls.

---

## Pattern 2: The Tool-Using Agent

### What LangChain Provides
```python
agent = create_tool_calling_agent(llm, tools, prompt)
executor = AgentExecutor(agent=agent, tools=tools)
result = executor.invoke({"input": "Calculate 17 * 23"})
```

### What It Actually Does
```python
def agent_executor(input_text, tools, max_iterations=10):
    messages = [{"role": "user", "content": input_text}]
    scratchpad = []

    for i in range(max_iterations):
        # Ask LLM what to do
        response = llm.invoke(
            messages + format_scratchpad(scratchpad),
            tools=tools
        )

        # Check for tool calls
        if response.tool_calls:
            for tool_call in response.tool_calls:
                # Execute the tool
                result = tools[tool_call.name](tool_call.args)

                # Add to scratchpad
                scratchpad.append({
                    "action": tool_call,
                    "observation": result
                })
        else:
            # No tool call = final answer
            return response.content

    raise Exception("Max iterations reached")
```

### The Insight
AgentExecutor is a while loop that alternates between LLM calls and tool execution. This is the ReAct pattern.

---

## Pattern 3: The Graph Agent (LangGraph)

### What LangGraph Provides
```python
workflow = StateGraph(AgentState)
workflow.add_node("think", think_node)
workflow.add_node("act", act_node)
workflow.add_conditional_edges("think", router)
app = workflow.compile()
result = app.invoke(initial_state)
```

### What It Actually Does
```python
def graph_executor(initial_state, nodes, edges, entry_point):
    state = initial_state
    current_node = entry_point

    while current_node != "END":
        # Execute current node
        node_fn = nodes[current_node]
        updates = node_fn(state)

        # Merge updates into state
        state = {**state, **updates}

        # Determine next node
        edge = edges[current_node]
        if callable(edge):  # Conditional edge
            current_node = edge(state)
        else:  # Direct edge
            current_node = edge

    return state
```

### The Insight
LangGraph is a state machine executor. Nodes are functions, edges are transitions, state flows through.

---

## Pattern 4: Multi-Agent (CrewAI Style)

### What CrewAI Provides
```python
researcher = Agent(role="Researcher", goal="Find information")
writer = Agent(role="Writer", goal="Create content")

crew = Crew(
    agents=[researcher, writer],
    tasks=[research_task, writing_task]
)
result = crew.kickoff()
```

### What It Actually Does
```python
def multi_agent_executor(agents, tasks):
    context = {}

    for task in tasks:
        # Find the assigned agent
        agent = task.agent

        # Build prompt with role context
        prompt = f"""
        You are a {agent.role}.
        Your goal: {agent.goal}

        Previous context: {context}

        Current task: {task.description}
        """

        # Execute
        result = llm.invoke(prompt, tools=agent.tools)

        # Accumulate context
        context[task.name] = result

    return context
```

### The Insight
Multi-agent is sequential execution with role-based prompting and shared context. Each "agent" is just a specialized prompt.

---

## The Layers of Abstraction

```
┌─────────────────────────────────────────────────────────────┐
│  YOUR CODE                                                  │
│  crew.kickoff() / chain.invoke() / app.stream()            │
├─────────────────────────────────────────────────────────────┤
│  FRAMEWORK LAYER                                            │
│  CrewAI / LangChain / LangGraph                            │
│  - Orchestration logic                                      │
│  - State management                                         │
│  - Tool routing                                             │
├─────────────────────────────────────────────────────────────┤
│  LLM CLIENT LAYER                                           │
│  langchain-community / Ollama client                       │
│  - API communication                                        │
│  - Message formatting                                       │
│  - Response parsing                                         │
├─────────────────────────────────────────────────────────────┤
│  OLLAMA API (LOCAL)                                         │
│  HTTP POST to localhost:11434                              │
│  - Model inference                                          │
│  - Tool use protocol                                        │
│  - Token management                                         │
└─────────────────────────────────────────────────────────────┘
```

---

## When to Use What

### Use LangChain When:
- Building standard RAG pipelines
- Need quick prototypes
- Want pre-built integrations
- Standard agent patterns suffice

### Use LangGraph When:
- Complex control flow (loops, branches)
- Need explicit state management
- Human-in-the-loop workflows
- Production agent deployments

### Use Raw SDK When:
- Learning how things work
- Need maximum control
- Custom patterns not in frameworks
- Minimal dependencies required

### Use Multi-Agent Frameworks When:
- Problems naturally decompose into roles
- Complex tasks with distinct phases
- Want separation of concerns
- Building agent teams

---

## The Framework Trade-off

| Aspect | Framework | Raw SDK |
|--------|-----------|---------|
| **Speed to prototype** | Fast | Slow |
| **Learning curve** | Medium | Low (but more code) |
| **Debugging** | Harder (abstractions) | Easier (direct) |
| **Flexibility** | Constrained | Unlimited |
| **Dependencies** | Many | Few |
| **Community support** | Strong | Self-reliant |

---

## The Golden Rule

> **Understand the patterns before using the frameworks.**

When you know that:
- A chain is just function composition
- An agent is just a while loop
- A graph is just a state machine
- Multi-agent is just role-based prompting

Then frameworks become *tools* you control, not *magic* you depend on.

---

## Building Your Own

Here's a minimal agent framework in ~50 lines:

```python
class SimpleAgent:
    def __init__(self, llm, tools, system_prompt):
        self.llm = llm
        self.tools = {t.name: t for t in tools}
        self.system_prompt = system_prompt

    def run(self, task, max_steps=10):
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": task}
        ]

        for _ in range(max_steps):
            response = self.llm.invoke(messages, tools=self.tools)

            if not response.tool_calls:
                return response.content

            for call in response.tool_calls:
                result = self.tools[call.name].invoke(call.args)
                messages.append({"role": "tool", "content": result})

        return "Max steps reached"
```

That's it. That's what frameworks do at their core.

---

> *"Master the fundamentals. Then use frameworks to move faster, not to hide complexity."*

**→ Continue to Phase 5: Multi-Agent Systems**
