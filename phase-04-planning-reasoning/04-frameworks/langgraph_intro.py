"""
LangGraph Introduction: Stateful Agent Graphs

WHY THIS EXISTS:
LangGraph extends LangChain with graph-based agent architectures.
While LangChain agents are linear (think → act → observe), LangGraph
enables complex flows with branching, loops, and persistent state.

THE KEY INSIGHT:
Agents are state machines. LangGraph makes this explicit.

RUN THIS:
    pip install langgraph langchain-community
    python3 langgraph_intro.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- How state flows through nodes
- How edges create control flow
- How to build custom agent loops
"""

import os
from dotenv import load_dotenv
from typing import TypedDict, Annotated, Sequence
import operator
import json

load_dotenv()

# Check for required packages
try:
    from langgraph.graph import StateGraph, END
    from langchain_community.chat_models import ChatOllama
    from langchain_core.messages import BaseMessage, HumanMessage, AIMessage
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    print("LangGraph not installed. Run: pip install langgraph langchain-community")


def demonstrate_langgraph():
    """Show LangGraph fundamentals."""
    print("=" * 60)
    print("LANGGRAPH: Stateful Agent Graphs")
    print("=" * 60)
    print()

    if not LANGGRAPH_AVAILABLE:
        show_conceptual_explanation()
        return

    # ============================================================
    # PART 1: Understanding State
    # ============================================================
    print("PART 1: State in LangGraph")
    print("-" * 40)
    print("""
LangGraph agents have explicit state that flows between nodes.
State is defined as a TypedDict:
""")

    # Define the state
    class AgentState(TypedDict):
        """State that flows through the graph."""
        messages: Annotated[Sequence[BaseMessage], operator.add]  # Accumulates
        current_step: str
        iteration: int

    print("""
class AgentState(TypedDict):
    messages: list       # Conversation history (accumulates)
    current_step: str    # Where we are in the workflow
    iteration: int       # How many loops we've done
""")

    # ============================================================
    # PART 2: Nodes are Functions
    # ============================================================
    print()
    print("PART 2: Nodes as Functions")
    print("-" * 40)
    print("""
Each node is a function that:
1. Receives the current state
2. Does some work
3. Returns state updates
""")

    model = ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.2"))

    def think_node(state: AgentState) -> dict:
        """The thinking/reasoning node."""
        messages = state["messages"]
        iteration = state.get("iteration", 0)

        # Add thinking prompt
        thinking_prompt = "Think step by step about how to answer this. What do you need to do?"

        # Get response
        response = model.invoke(messages + [HumanMessage(content=thinking_prompt)])

        return {
            "messages": [AIMessage(content=f"[Thinking] {response.content}")],
            "current_step": "think",
            "iteration": iteration + 1
        }

    def respond_node(state: AgentState) -> dict:
        """The final response node."""
        messages = state["messages"]

        # Generate final response
        response_prompt = "Based on your thinking, provide a clear, concise final answer."
        response = model.invoke(messages + [HumanMessage(content=response_prompt)])

        return {
            "messages": [AIMessage(content=f"[Answer] {response.content}")],
            "current_step": "respond"
        }

    def should_continue(state: AgentState) -> str:
        """Decide whether to continue thinking or respond."""
        iteration = state.get("iteration", 0)

        # Simple rule: think once, then respond
        if iteration >= 1:
            return "respond"
        return "think"

    # ============================================================
    # PART 3: Building the Graph
    # ============================================================
    print()
    print("PART 3: Building the Graph")
    print("-" * 40)
    print("""
Graphs connect nodes with edges:

    START → think_node → (condition) → respond_node → END
                ↑              |
                └──────────────┘ (loop back if needed)
""")

    # Create the graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("think", think_node)
    workflow.add_node("respond", respond_node)

    # Add edges
    workflow.set_entry_point("think")

    workflow.add_conditional_edges(
        "think",
        should_continue,
        {
            "think": "think",    # Loop back
            "respond": "respond" # Move forward
        }
    )

    workflow.add_edge("respond", END)

    # Compile
    app = workflow.compile()

    # ============================================================
    # PART 4: Running the Graph
    # ============================================================
    print()
    print("PART 4: Running the Graph")
    print("-" * 40)

    # Run with a question
    initial_state = {
        "messages": [HumanMessage(content="What are three benefits of exercise?")],
        "current_step": "start",
        "iteration": 0
    }

    print("Initial question: 'What are three benefits of exercise?'")
    print()
    print("Executing graph...")
    print()

    # Run and show state at each step
    for step in app.stream(initial_state):
        node_name = list(step.keys())[0]
        node_output = step[node_name]

        print(f"📍 Node: {node_name}")
        if "messages" in node_output:
            for msg in node_output["messages"]:
                content = msg.content if hasattr(msg, 'content') else str(msg)
                print(f"   {content[:200]}{'...' if len(content) > 200 else ''}")
        print()

    # ============================================================
    # SUMMARY
    # ============================================================
    print()
    print("=" * 60)
    print("LANGGRAPH KEY CONCEPTS")
    print("=" * 60)
    print("""
1. STATE IS EXPLICIT
   Unlike LangChain agents where state is implicit,
   LangGraph makes you define exactly what state flows.

2. NODES ARE FUNCTIONS
   Each node: (state) → state_updates
   Pure functions that transform state.

3. EDGES DEFINE FLOW
   - Regular edges: A → B (always)
   - Conditional edges: A → B or C (based on state)

4. GRAPHS CAN LOOP
   Unlike chains (linear), graphs support cycles.
   This enables iterative refinement.

5. COMPILATION PRODUCES AN APP
   workflow.compile() creates a runnable application
   that can be streamed, invoked, or deployed.

WHEN TO USE LANGGRAPH:

✅ Complex agent workflows with branching
✅ Multi-step reasoning with loops
✅ Human-in-the-loop workflows
✅ Persistent state across interactions
✅ Production agent deployments

THE MENTAL MODEL:

┌────────────────────────────────────────────────────────────┐
│                                                            │
│  LangChain Chain:  A → B → C  (linear pipeline)           │
│                                                            │
│  LangGraph Graph:  A → B → C                              │
│                    ↑   ↓                                   │
│                    └─ D ← (branching, looping)            │
│                                                            │
└────────────────────────────────────────────────────────────┘

→ See 04-frameworks/under_the_hood.md for deeper framework analysis
""")


def show_conceptual_explanation():
    """Show explanation without running code."""
    print("""
LANGGRAPH EXPLAINED (Conceptual)
================================

LangGraph is LangChain's solution for complex agent architectures.
Let's understand the key concepts:

1. THE PROBLEM WITH CHAINS
   -------------------------
   LangChain chains are linear: A → B → C

   But real agents need:
   - Loops (retry until success)
   - Branching (if X, do Y, else do Z)
   - State that persists and accumulates

2. GRAPHS TO THE RESCUE
   ----------------------
   Graphs allow any topology:

   ┌─────────────────────────────────────────┐
   │                                         │
   │    START                                │
   │      ↓                                  │
   │   [think]  ←───────┐                   │
   │      ↓             │                   │
   │   {decide}         │ (loop back)       │
   │    ↓    ↓          │                   │
   │  [act]  [done] ────┘                   │
   │    ↓                                    │
   │   END                                   │
   │                                         │
   └─────────────────────────────────────────┘

3. STATE IS EXPLICIT
   -------------------
   You define exactly what data flows:

   class AgentState(TypedDict):
       messages: list        # Chat history
       current_tool: str     # What we're using
       observations: list    # Tool results
       final_answer: str     # Output

4. NODES TRANSFORM STATE
   -----------------------
   Each node is a function:

   def think_node(state):
       # Receive current state
       messages = state["messages"]

       # Do work
       response = llm.invoke(messages)

       # Return updates (merged with state)
       return {"messages": [response]}

5. EDGES CONTROL FLOW
   --------------------
   # Always go A → B
   graph.add_edge("A", "B")

   # Conditionally go A → B or C
   graph.add_conditional_edges(
       "A",
       decide_function,  # Returns "B" or "C"
       {"B": "node_b", "C": "node_c"}
   )

6. WHY THIS MATTERS
   ------------------
   - Agents as state machines (clear, debuggable)
   - Support for human-in-the-loop
   - Checkpointing and resumption
   - Production-ready patterns

To run the full demo, install:
   pip install langgraph langchain-community
""")


if __name__ == "__main__":
    demonstrate_langgraph()
