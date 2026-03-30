"""
Shared Memory Communication: Central Knowledge Store

WHY THIS EXISTS:
This demonstrates how agents can communicate through a shared memory store.
Instead of passing context directly, agents read/write to a common knowledge base.

UNDER THE HOOD:
Shared memory is just a data structure that accumulates information.
Each "agent" (LLM call) reads from and writes to this shared state.
This is simpler than message passing but requires careful key management.

RUN THIS:
    python3 shared_memory.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- All agents can see the full shared context
- Information accumulates over time
- No explicit message passing needed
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
import time
from dataclasses import dataclass, field
from typing import Dict, Any, List
from datetime import datetime

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

@dataclass
class SharedMemory:
    """
    A shared memory store for multi-agent communication.

    UNDER THE HOOD:
    This is just a dictionary that all agents can read from and write to.
    The "magic" is that each agent's output becomes available to all others.

    Pattern: BLACKBOARD ARCHITECTURE
    - Central data store
    - Agents read what they need
    - Agents write their contributions
    - No direct agent-to-agent communication
    """

    store: Dict[str, Any] = field(default_factory=dict)
    history: List[Dict] = field(default_factory=list)

    def write(self, key: str, value: Any, author: str):
        """Write to shared memory."""
        self.store[key] = value
        self.history.append({
            "action": "write",
            "key": key,
            "author": author,
            "timestamp": datetime.now().isoformat(),
            "value_preview": str(value)[:100]
        })

    def read(self, key: str) -> Any:
        """Read from shared memory."""
        return self.store.get(key)

    def read_all(self) -> Dict[str, Any]:
        """Read entire memory state."""
        return self.store.copy()

    def get_keys(self) -> List[str]:
        """Get all available keys."""
        return list(self.store.keys())

    def format_for_agent(self) -> str:
        """Format memory contents for an agent prompt."""
        if not self.store:
            return "SHARED MEMORY: Empty"

        formatted = "SHARED MEMORY CONTENTS:\n"
        for key, value in self.store.items():
            value_str = str(value)
            if len(value_str) > 500:
                value_str = value_str[:500] + "..."
            formatted += f"\n[{key}]:\n{value_str}\n"
        return formatted


class SharedMemoryAgent:
    """
    An agent that communicates via shared memory.

    UNDER THE HOOD:
    Same as other agents - an LLM call with a role prompt.
    The difference is HOW context is provided: via shared memory dump.
    """

    def __init__(self, name: str, role: str, client: OllamaClient):
        self.name = name
        self.role = role
        self.client = client

    def execute(self, task: str, memory: SharedMemory, output_key: str) -> str:
        """
        Execute task using shared memory for context.

        UNDER THE HOOD:
        1. Read from shared memory
        2. Make LLM call with memory as context
        3. Write output back to shared memory
        """

        # Build prompt with shared memory
        memory_context = memory.format_for_agent()

        prompt = f"""You are a {self.role}.

{memory_context}

YOUR TASK:
{task}

Provide your output. Be thorough and focused on your specific role."""

        start_time = time.time()

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        output = response.content[0].text
        elapsed = time.time() - start_time

        # Write output to shared memory
        memory.write(output_key, output, self.name)

        return output


def run_shared_memory_demo(client: OllamaClient, task: str) -> dict:
    """
    Demonstrate shared memory communication pattern.

    UNDER THE HOOD - The Pattern:
    1. Initialize empty shared memory
    2. Each agent reads memory, does work, writes result back
    3. Later agents see ALL previous work automatically

    This is simpler than explicit message passing!
    """

    print("\n" + "="*60)
    print("UNDER THE HOOD: Shared Memory Communication")
    print("="*60)
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │              SHARED MEMORY PATTERN                          │
    │                                                             │
    │                 ┌─────────────────┐                        │
    │                 │ SHARED MEMORY   │                        │
    │                 │                 │                        │
    │                 │ research: ...   │                        │
    │                 │ analysis: ...   │                        │
    │                 │ critique: ...   │                        │
    │                 └────────┬────────┘                        │
    │                          │                                  │
    │         ┌────────────────┼────────────────┐                │
    │         │                │                │                │
    │    ┌────▼────┐     ┌────▼────┐     ┌────▼────┐           │
    │    │RESEARCHER│     │ ANALYST │     │ CRITIC  │           │
    │    │  read/   │     │  read/  │     │  read/  │           │
    │    │  write   │     │  write  │     │  write  │           │
    │    └──────────┘     └─────────┘     └─────────┘           │
    │                                                             │
    │    KEY INSIGHT: No direct communication between agents!    │
    │    They all just read from and write to shared memory.     │
    └─────────────────────────────────────────────────────────────┘
    """)

    # Initialize shared memory
    memory = SharedMemory()
    memory.write("task", task, "system")

    # Create agents
    researcher = SharedMemoryAgent(
        name="Researcher",
        role="Expert Research Specialist who finds facts and data",
        client=client
    )

    analyst = SharedMemoryAgent(
        name="Analyst",
        role="Senior Data Analyst who identifies patterns and insights",
        client=client
    )

    critic = SharedMemoryAgent(
        name="Critic",
        role="Critical Reviewer who finds weaknesses and counterarguments",
        client=client
    )

    synthesizer = SharedMemoryAgent(
        name="Synthesizer",
        role="Expert Synthesizer who combines diverse viewpoints into coherent conclusions",
        client=client
    )

    results = []

    # Agent 1: Researcher
    print("\n" + "-"*60)
    print("🔬 RESEARCHER reads shared memory, does research, writes back")
    print("-"*60)
    print(f"   Memory keys before: {memory.get_keys()}")

    start = time.time()
    researcher.execute(
        "Research the topic in shared memory. Find 3-5 key facts or statistics.",
        memory,
        "research"
    )
    elapsed = time.time() - start

    print(f"   Memory keys after: {memory.get_keys()}")
    print(f"   Completed in {elapsed:.1f}s")
    results.append({"agent": "researcher", "time": elapsed})

    # Agent 2: Analyst
    print("\n" + "-"*60)
    print("📊 ANALYST reads shared memory (including research), writes analysis")
    print("-"*60)
    print(f"   Memory keys before: {memory.get_keys()}")

    start = time.time()
    analyst.execute(
        "Analyze the research in shared memory. Identify patterns and implications.",
        memory,
        "analysis"
    )
    elapsed = time.time() - start

    print(f"   Memory keys after: {memory.get_keys()}")
    print(f"   Completed in {elapsed:.1f}s")
    results.append({"agent": "analyst", "time": elapsed})

    # Agent 3: Critic
    print("\n" + "-"*60)
    print("🔍 CRITIC reads all previous work, writes critique")
    print("-"*60)
    print(f"   Memory keys before: {memory.get_keys()}")

    start = time.time()
    critic.execute(
        "Review the research and analysis in shared memory. Identify weaknesses, gaps, or counterarguments.",
        memory,
        "critique"
    )
    elapsed = time.time() - start

    print(f"   Memory keys after: {memory.get_keys()}")
    print(f"   Completed in {elapsed:.1f}s")
    results.append({"agent": "critic", "time": elapsed})

    # Agent 4: Synthesizer
    print("\n" + "-"*60)
    print("✨ SYNTHESIZER reads everything, creates final output")
    print("-"*60)
    print(f"   Memory keys before: {memory.get_keys()}")

    start = time.time()
    final_output = synthesizer.execute(
        "Synthesize all the information in shared memory (research, analysis, critique) into a balanced, comprehensive summary (2-3 paragraphs).",
        memory,
        "synthesis"
    )
    elapsed = time.time() - start

    print(f"   Memory keys after: {memory.get_keys()}")
    print(f"   Completed in {elapsed:.1f}s")
    results.append({"agent": "synthesizer", "time": elapsed})

    total_time = sum(r["time"] for r in results)

    return {
        "approach": "shared_memory",
        "task": task,
        "memory_final_state": memory.read_all(),
        "memory_history": memory.history,
        "agent_timings": results,
        "final_output": final_output,
        "total_time_seconds": total_time,
        "api_calls": 4
    }


def demonstrate_shared_memory():
    """Demonstrate shared memory communication."""

    print("="*60)
    print("SHARED MEMORY: Central Knowledge Store")
    print("="*60)

    client = get_client()

    task = """Evaluate the environmental impact of electric vehicles compared to
    traditional gasoline vehicles. Consider manufacturing, usage, and disposal."""

    print(f"\nTask: {task[:80]}...")

    result = run_shared_memory_demo(client, task)

    # Summary
    print("\n" + "="*60)
    print("SHARED MEMORY APPROACH: Summary")
    print("="*60)

    print(f"""
WHAT HAPPENED:
1. Initialized shared memory with the task
2. Each agent read from memory, did their work, wrote back
3. Later agents automatically saw all previous contributions

STATISTICS:
- API calls: {result['api_calls']}
- Total time: {result['total_time_seconds']:.1f}s
- Final memory keys: {list(result['memory_final_state'].keys())}

THE SHARED MEMORY PATTERN:

    Benefits:
    ✅ Simple to implement
    ✅ No complex routing logic
    ✅ All information available to all agents
    ✅ Easy to add new agents

    Trade-offs:
    ⚠️ Memory can grow large
    ⚠️ Agents see EVERYTHING (no privacy)
    ⚠️ Order of execution matters

WHEN TO USE:
- Tasks where all agents need full context
- Sequential workflows
- Simple multi-agent setups

UNDER THE HOOD:
The "shared memory" is just a dictionary. Each agent:
1. Receives the dictionary contents in its prompt
2. Does its LLM call
3. Has its output added to the dictionary

No magic - just structured data passing!

→ Next: See message_passing.py for direct agent-to-agent communication
""")

    # Show final output
    print("\n" + "="*60)
    print("FINAL OUTPUT:")
    print("="*60)
    print(result["final_output"])

    # Save results
    results_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(results_dir, "..", "results", "shared_memory_results.json")

    with open(results_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n\nResults saved to results/shared_memory_results.json")

    return result


if __name__ == "__main__":
    demonstrate_shared_memory()