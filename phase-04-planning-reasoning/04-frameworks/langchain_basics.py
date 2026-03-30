"""
LangChain Basics: Chains, Prompts, and Agents

WHY THIS EXISTS:
LangChain is the most popular framework for building LLM applications.
This module shows how it works and what it does under the hood.

THE PHILOSOPHY:
LangChain provides abstractions for common patterns.
Understanding these abstractions makes you a better builder.

RUN THIS:
    pip install langchain langchain-community
    python3 langchain_basics.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- How chains compose operations
- What happens behind the "|" operator
- How agents use tools
"""

import os
from dotenv import load_dotenv

load_dotenv()

# Check for required packages
try:
    from langchain_community.chat_models import ChatOllama
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain.agents import create_tool_calling_agent, AgentExecutor
    from langchain_core.tools import tool
    LANGCHAIN_AVAILABLE = True
except ImportError:
    LANGCHAIN_AVAILABLE = False
    print("LangChain not installed. Run: pip install langchain langchain-community")


def demonstrate_langchain_basics():
    """Show LangChain fundamentals with explanations."""
    print("=" * 60)
    print("LANGCHAIN BASICS: Understanding the Framework")
    print("=" * 60)
    print()

    if not LANGCHAIN_AVAILABLE:
        show_conceptual_explanation()
        return

    # ============================================================
    # PART 1: The Basic Chain
    # ============================================================
    print("PART 1: Basic Chains")
    print("-" * 40)
    print("""
A chain is a sequence of operations: prompt → model → parser

In LangChain, you write:
    chain = prompt | model | parser

This "|" operator is syntactic sugar for:
    def chain(input):
        formatted = prompt.format(input)
        response = model.invoke(formatted)
        output = parser.parse(response)
        return output
""")

    # Create a simple chain
    model = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2"))
    prompt = ChatPromptTemplate.from_template(
        "Explain {topic} in one sentence for a beginner."
    )
    parser = StrOutputParser()

    # The chain
    chain = prompt | model | parser

    print("Testing simple chain...")
    result = chain.invoke({"topic": "recursion"})
    print(f"\nInput: 'recursion'")
    print(f"Output: {result}")

    # ============================================================
    # PART 2: What's Really Happening
    # ============================================================
    print()
    print("PART 2: Under the Hood")
    print("-" * 40)
    print("""
Let's see each step explicitly:
""")

    # Step by step
    topic = "machine learning"

    # Step 1: Format the prompt
    formatted = prompt.format(topic=topic)
    print(f"1. Prompt formatted:")
    print(f"   '{formatted}'")

    # Step 2: Send to model
    response = model.invoke(formatted)
    print(f"\n2. Model response (raw):")
    print(f"   Type: {type(response).__name__}")
    print(f"   Content: {response.content[:100]}...")

    # Step 3: Parse output
    parsed = parser.invoke(response)
    print(f"\n3. Parsed output:")
    print(f"   '{parsed}'")

    # ============================================================
    # PART 3: Tools in LangChain
    # ============================================================
    print()
    print("PART 3: Tools and Agents")
    print("-" * 40)
    print("""
LangChain tools are decorated functions that become callable by the LLM.
The @tool decorator adds metadata that LangChain uses to:
1. Describe the tool to the LLM
2. Parse the LLM's tool calls
3. Execute the function
4. Return results
""")

    # Define tools using the @tool decorator
    @tool
    def multiply(a: int, b: int) -> int:
        """Multiply two numbers together."""
        return a * b

    @tool
    def add(a: int, b: int) -> int:
        """Add two numbers together."""
        return a + b

    # Show tool metadata
    print(f"Tool 'multiply' metadata:")
    print(f"  Name: {multiply.name}")
    print(f"  Description: {multiply.description}")
    print(f"  Args schema: {multiply.args_schema.schema()}")

    # Create an agent with tools
    tools = [multiply, add]

    agent_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful math assistant. Use tools to perform calculations."),
        ("human", "{input}"),
        ("placeholder", "{agent_scratchpad}")
    ])

    agent = create_tool_calling_agent(model, tools, agent_prompt)
    agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=False)

    print("\nTesting agent with tools...")
    result = agent_executor.invoke({"input": "What is 7 times 8, plus 15?"})
    print(f"\nInput: 'What is 7 times 8, plus 15?'")
    print(f"Output: {result['output']}")

    # ============================================================
    # PART 4: The Agent Loop (What AgentExecutor Does)
    # ============================================================
    print()
    print("PART 4: The Agent Loop Explained")
    print("-" * 40)
    print("""
AgentExecutor implements the ReAct loop we saw earlier:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  while not done:                                            │
│      # 1. Ask LLM what to do                               │
│      action = agent.plan(input, previous_steps)            │
│                                                             │
│      if action.is_final_answer:                            │
│          return action.answer                               │
│                                                             │
│      # 2. Execute the tool                                 │
│      observation = tools[action.tool].invoke(action.input) │
│                                                             │
│      # 3. Add to scratchpad                                │
│      previous_steps.append((action, observation))          │
│                                                             │
└─────────────────────────────────────────────────────────────┘

The "agent_scratchpad" placeholder accumulates the thought/action/observation
history, giving the LLM context about what it's already tried.
""")

    print()
    print("=" * 60)
    print("KEY TAKEAWAYS")
    print("=" * 60)
    print("""
1. CHAINS ARE PIPELINES
   prompt | model | parser
   Each step transforms data for the next.

2. THE "|" OPERATOR IS COMPOSITION
   It's not magic - it's just chaining .invoke() calls.

3. TOOLS ARE DECORATED FUNCTIONS
   @tool adds metadata (name, description, schema)
   that tells the LLM how to use them.

4. AGENTS ARE ReAct LOOPS
   AgentExecutor implements think → act → observe → repeat.

5. FRAMEWORK = PATTERNS + CONVENIENCE
   LangChain doesn't do anything you couldn't do yourself.
   It packages common patterns into reusable components.

WHEN TO USE LANGCHAIN:
✅ Rapid prototyping
✅ Standard patterns (RAG, agents, chains)
✅ Integration with many services
✅ When you want batteries-included

WHEN TO BUILD FROM SCRATCH:
✅ Learning how things work
✅ Custom/unusual patterns
✅ Maximum control
✅ Minimal dependencies

→ Next: See langgraph_intro.py for stateful agent graphs
""")


def show_conceptual_explanation():
    """Show explanation without running code."""
    print("""
LANGCHAIN EXPLAINED (Conceptual)
================================

LangChain provides building blocks for LLM applications.
Let's understand the key concepts:

1. CHAINS
   --------
   A chain is a sequence of operations:

   # The LangChain way:
   chain = prompt | model | parser

   # What it actually does:
   def chain(input):
       step1 = prompt.format(input)      # Format prompt
       step2 = model.invoke(step1)       # Call LLM
       step3 = parser.parse(step2)       # Parse output
       return step3

2. PROMPTS
   --------
   Templates that turn variables into LLM input:

   prompt = ChatPromptTemplate.from_template(
       "Translate {text} to {language}"
   )

   # prompt.format(text="hello", language="French")
   # → "Translate hello to French"

3. TOOLS
   ------
   Functions that LLMs can call:

   @tool
   def search(query: str) -> str:
       '''Search the web for information.'''
       return do_search(query)

   # The decorator adds:
   # - name: "search"
   # - description: "Search the web for information."
   # - args_schema: {"query": {"type": "string"}}

4. AGENTS
   -------
   LLMs that decide which tools to use:

   agent = create_tool_calling_agent(
       llm=model,
       tools=[search, calculate],
       prompt=agent_prompt
   )

   # The agent:
   # 1. Receives a question
   # 2. Decides which tool to use
   # 3. Executes the tool
   # 4. Reasons about the result
   # 5. Repeats or returns answer

5. WHY USE FRAMEWORKS?
   --------------------
   - Saves time on common patterns
   - Tested, documented, maintained
   - Integrations with many services
   - Community and ecosystem

   But always understand what's underneath!

To run the full demo, install:
   pip install langchain langchain-community
""")


if __name__ == "__main__":
    demonstrate_langchain_basics()
