"""
Plan-and-Execute: The ReAct Pattern

WHY THIS EXISTS:
This implements the ReAct (Reason + Act) pattern, one of the most
important agentic patterns. The agent thinks before acting,
acts, observes the result, and reasons again.

THE PATTERN:
Thought → Action → Observation → Thought → ...

This is how production agents work.

RUN THIS:
    python3 plan_and_execute.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Explicit planning before execution
- Reasoning between each action
- Adaptation based on observations
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
from dotenv import load_dotenv
import json
import re
from typing import Optional

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# ============================================================
# SIMULATED TOOLS FOR THE AGENT
# ============================================================

def search(query: str) -> str:
    """Simulated web search."""
    # Simulated search results
    results = {
        "capital of france": "Paris is the capital and largest city of France.",
        "population of paris": "The population of Paris is approximately 2.1 million in the city proper, and about 12 million in the metropolitan area.",
        "eiffel tower height": "The Eiffel Tower is 330 meters (1,083 feet) tall, including antennas.",
        "france gdp": "France has a GDP of approximately $2.78 trillion USD (2023), making it the 7th largest economy in the world.",
        "python programming": "Python is a high-level programming language known for its simplicity and readability.",
        "machine learning basics": "Machine learning is a subset of AI that enables systems to learn from data without being explicitly programmed.",
    }

    query_lower = query.lower()
    for key, value in results.items():
        if key in query_lower or any(word in query_lower for word in key.split()):
            return value

    return f"Search results for '{query}': No specific information found. Try a more specific query."


def calculate(expression: str) -> str:
    """Simulated calculator."""
    try:
        # Safe evaluation
        result = eval(expression, {"__builtins__": {}}, {"abs": abs, "round": round, "min": min, "max": max})
        return f"Result: {result}"
    except Exception as e:
        return f"Calculation error: {e}"


def lookup_database(entity: str) -> str:
    """Simulated database lookup."""
    database = {
        "paris": {"type": "city", "country": "France", "population": 2161000, "area_km2": 105.4},
        "france": {"type": "country", "capital": "Paris", "population": 67750000, "gdp_usd": 2780000000000},
        "eiffel tower": {"type": "landmark", "city": "Paris", "height_m": 330, "built": 1889},
    }

    entity_lower = entity.lower()
    if entity_lower in database:
        return f"Database record for {entity}: {json.dumps(database[entity_lower])}"
    return f"No database record found for '{entity}'"


AVAILABLE_TOOLS = {
    "search": {"fn": search, "description": "Search the web for information"},
    "calculate": {"fn": calculate, "description": "Perform mathematical calculations"},
    "lookup": {"fn": lookup_database, "description": "Look up entity in database"},
}


# ============================================================
# ReAct AGENT IMPLEMENTATION
# ============================================================

class ReActAgent:
    """
    An agent that implements the ReAct pattern.

    ReAct = Reasoning + Acting

    The pattern:
    1. Thought: Reason about what to do next
    2. Action: Choose and execute a tool
    3. Observation: See the result
    4. Repeat until task is complete
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.max_iterations = 10

    def run(self, task: str) -> dict:
        """Execute a task using the ReAct pattern."""

        # Build the system prompt
        tools_desc = "\n".join([f"- {name}: {info['description']}" for name, info in AVAILABLE_TOOLS.items()])

        system_prompt = f"""You are an AI assistant that solves problems step by step using the ReAct pattern.

Available tools:
{tools_desc}

For each step, you must respond in EXACTLY this format:

Thought: [Your reasoning about what to do next]
Action: [tool_name]: [input]

OR if you have the final answer:

Thought: [Your reasoning about why you're done]
Final Answer: [Your complete answer to the original question]

Rules:
1. Always start with a Thought
2. Use ONLY the available tools
3. One action per response
4. When you have enough information, provide Final Answer
5. Be concise but thorough

Begin!"""

        # Initialize conversation
        messages = [{"role": "user", "content": f"Task: {task}"}]
        trajectory = []

        for iteration in range(self.max_iterations):
            # Get agent's response
            response = self.client.messages.create(
                model="claude-sonnet-4-20250514",
                max_tokens=500,
                system=system_prompt,
                messages=messages
            )

            agent_response = response.content[0].text
            trajectory.append({"type": "agent", "content": agent_response})

            # Parse the response
            thought, action, final_answer = self._parse_response(agent_response)

            step_info = {
                "iteration": iteration + 1,
                "thought": thought,
                "action": action,
                "final_answer": final_answer
            }

            # Check if we have a final answer
            if final_answer:
                step_info["observation"] = None
                trajectory.append({"type": "complete", "content": final_answer})
                return {
                    "task": task,
                    "final_answer": final_answer,
                    "iterations": iteration + 1,
                    "trajectory": trajectory
                }

            # Execute the action
            if action:
                tool_name, tool_input = action
                observation = self._execute_tool(tool_name, tool_input)
                step_info["observation"] = observation

                trajectory.append({"type": "observation", "content": observation})

                # Add to conversation
                messages.append({"role": "assistant", "content": agent_response})
                messages.append({"role": "user", "content": f"Observation: {observation}"})
            else:
                # No valid action, prompt to continue
                messages.append({"role": "assistant", "content": agent_response})
                messages.append({"role": "user", "content": "Please continue with a valid action or provide a final answer."})

        return {
            "task": task,
            "final_answer": "Max iterations reached without conclusion",
            "iterations": self.max_iterations,
            "trajectory": trajectory
        }

    def _parse_response(self, response: str) -> tuple:
        """Parse the agent's response into thought, action, and final answer."""
        thought = None
        action = None
        final_answer = None

        # Extract thought
        thought_match = re.search(r'Thought:\s*(.+?)(?=Action:|Final Answer:|$)', response, re.DOTALL | re.IGNORECASE)
        if thought_match:
            thought = thought_match.group(1).strip()

        # Check for final answer
        final_match = re.search(r'Final Answer:\s*(.+)', response, re.DOTALL | re.IGNORECASE)
        if final_match:
            final_answer = final_match.group(1).strip()
            return thought, None, final_answer

        # Extract action
        action_match = re.search(r'Action:\s*(\w+):\s*(.+?)(?=\n|$)', response, re.IGNORECASE)
        if action_match:
            tool_name = action_match.group(1).strip().lower()
            tool_input = action_match.group(2).strip()
            action = (tool_name, tool_input)

        return thought, action, final_answer

    def _execute_tool(self, tool_name: str, tool_input: str) -> str:
        """Execute a tool and return the observation."""
        if tool_name in AVAILABLE_TOOLS:
            try:
                result = AVAILABLE_TOOLS[tool_name]["fn"](tool_input)
                return result
            except Exception as e:
                return f"Error executing {tool_name}: {e}"
        return f"Unknown tool: {tool_name}. Available tools: {list(AVAILABLE_TOOLS.keys())}"


def demonstrate_react():
    """Demonstrate the ReAct pattern."""
    print("=" * 60)
    print("PLAN-AND-EXECUTE: The ReAct Pattern")
    print("=" * 60)
    print()

    client = get_client()
    agent = ReActAgent(client)

    # Test tasks
    tasks = [
        "What is the population density of Paris? (population per square kilometer)",
        "How much taller is the Eiffel Tower than a 50-story building (assume 4 meters per story)?",
        "What percentage of France's population lives in Paris metropolitan area?",
    ]

    all_results = []

    for task in tasks:
        print(f"\n{'='*60}")
        print(f"TASK: {task}")
        print("=" * 60)

        result = agent.run(task)
        all_results.append(result)

        # Display trajectory
        print("\nTRAJECTORY:")
        print("-" * 40)

        step_num = 0
        for item in result["trajectory"]:
            if item["type"] == "agent":
                step_num += 1
                print(f"\n[Step {step_num}]")
                # Parse and display nicely
                content = item["content"]
                if "Thought:" in content:
                    thought_part = content.split("Thought:")[1].split("Action:")[0].split("Final Answer:")[0].strip()
                    print(f"💭 Thought: {thought_part[:150]}{'...' if len(thought_part) > 150 else ''}")
                if "Action:" in content:
                    action_part = content.split("Action:")[1].split("\n")[0].strip()
                    print(f"🔧 Action: {action_part}")
                if "Final Answer:" in content:
                    answer_part = content.split("Final Answer:")[1].strip()
                    print(f"✅ Final: {answer_part[:200]}{'...' if len(answer_part) > 200 else ''}")

            elif item["type"] == "observation":
                print(f"👁️ Observation: {item['content'][:100]}{'...' if len(item['content']) > 100 else ''}")

        print(f"\n📊 Completed in {result['iterations']} iterations")
        print(f"📝 Final Answer: {result['final_answer'][:300]}...")

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: The ReAct Pattern")
    print("=" * 60)
    print("""
THE ReAct LOOP:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  Task: "What is the population density of Paris?"          │
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ THOUGHT                                              │   │
│  │ "I need to find population and area of Paris"       │   │
│  └──────────────────────┬──────────────────────────────┘   │
│                         │                                   │
│                         ▼                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ ACTION                                               │   │
│  │ lookup: paris                                        │   │
│  └──────────────────────┬──────────────────────────────┘   │
│                         │                                   │
│                         ▼                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ OBSERVATION                                          │   │
│  │ {population: 2161000, area_km2: 105.4}              │   │
│  └──────────────────────┬──────────────────────────────┘   │
│                         │                                   │
│                         ▼                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ THOUGHT                                              │   │
│  │ "Now I can calculate: 2161000 / 105.4"              │   │
│  └──────────────────────┬──────────────────────────────┘   │
│                         │                                   │
│                         ▼                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ ACTION                                               │   │
│  │ calculate: 2161000 / 105.4                          │   │
│  └──────────────────────┬──────────────────────────────┘   │
│                         │                                   │
│                         ▼                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ OBSERVATION                                          │   │
│  │ Result: 20502.8                                      │   │
│  └──────────────────────┬──────────────────────────────┘   │
│                         │                                   │
│                         ▼                                   │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ FINAL ANSWER                                         │   │
│  │ "Paris has ~20,503 people per square kilometer"     │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘

WHY ReAct WORKS:

1. EXPLICIT REASONING
   The agent states its reasoning before acting.
   This catches logical errors early.

2. GROUNDED IN OBSERVATIONS
   Decisions are based on actual tool results,
   not hallucinated facts.

3. ADAPTABLE
   If an action fails or returns unexpected results,
   the agent can reason about what to do next.

4. DEBUGGABLE
   The full thought → action → observation trace
   makes it easy to understand and fix issues.

ReAct IS THE FOUNDATION OF MODERN AGENTS:
- LangChain agents use this pattern
- AutoGPT uses this pattern
- Claude's tool use is essentially ReAct

→ Next: See how frameworks like LangChain implement this in 04-frameworks/
""")

    # Save results
    with open("results/react_results.json", "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    print("\nResults saved to results/react_results.json")


if __name__ == "__main__":
    demonstrate_react()