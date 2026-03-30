"""
Specialized Agents: Each Agent Has a Role

WHY THIS EXISTS:
This demonstrates how splitting work across specialized "agents" improves
quality and debuggability. We'll see exactly what happens under the hood.

UNDER THE HOOD:
"Multiple agents" = multiple LLM calls with different role prompts.
Each "agent" is just the same LLM with a specialized persona injected.

RUN THIS:
    python3 specialized_agents.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Each agent has a focused role
- Information passes between agents
- Easier to identify and fix issues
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
from dataclasses import dataclass
from typing import Optional

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

@dataclass
class AgentResult:
    """Result from an agent's work."""
    agent_name: str
    role: str
    output: str
    time_seconds: float
    tokens_used: int


class SpecializedAgent:
    """
    A specialized agent with a specific role.

    UNDER THE HOOD:
    This is NOT a separate AI or model. It's the SAME LLM called with
    a different system prompt that defines its role and focus.

    The "specialization" comes entirely from prompt engineering.
    """

    def __init__(self, name: str, role: str, goal: str, client: OllamaClient):
        self.name = name
        self.role = role
        self.goal = goal
        self.client = client

    def execute(self, task: str, context: Optional[str] = None) -> AgentResult:
        """
        Execute this agent's task.

        UNDER THE HOOD:
        This is a single LLM call with:
        1. System prompt defining the role
        2. Any context from previous agents
        3. The specific task for this agent
        """

        # Build the specialized prompt
        system_prompt = f"""You are a {self.role}.

YOUR ROLE: {self.role}
YOUR GOAL: {self.goal}

IMPORTANT: Focus ONLY on your specific role. Do not try to do other agents' jobs.
Be thorough in YOUR area of expertise."""

        # Build the user message with context
        if context:
            user_message = f"""CONTEXT FROM PREVIOUS WORK:
{context}

YOUR TASK:
{task}

Provide your specialized output based on your role as {self.role}."""
        else:
            user_message = f"""YOUR TASK:
{task}

Provide your specialized output based on your role as {self.role}."""

        start_time = time.time()

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}]
        )

        elapsed = time.time() - start_time

        return AgentResult(
            agent_name=self.name,
            role=self.role,
            output=response.content[0].text,
            time_seconds=elapsed,
            tokens_used=response.usage.input_tokens + response.usage.output_tokens
        )


def run_specialized_agents(client: OllamaClient, task: str) -> dict:
    """
    Run a team of specialized agents on a task.

    UNDER THE HOOD - What's REALLY happening:
    1. LLM call #1: Same LLM with "researcher" prompt
    2. LLM call #2: Same LLM with "analyst" prompt + researcher output
    3. LLM call #3: Same LLM with "writer" prompt + analyst output

    There's only ONE AI (Claude). The "agents" are just different prompts.
    """

    print("\n" + "="*60)
    print("UNDER THE HOOD: What's happening with specialized agents")
    print("="*60)
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │                   MULTIPLE LLM CALLS                        │
    │                   (Same model, different prompts)           │
    │                                                             │
    │  Call 1: "You are a RESEARCHER..."                         │
    │     │                                                       │
    │     ▼                                                       │
    │  [Research Output]                                          │
    │     │                                                       │
    │     ▼                                                       │
    │  Call 2: "You are an ANALYST..."                           │
    │          "Here's the research: [Research Output]"           │
    │     │                                                       │
    │     ▼                                                       │
    │  [Analysis Output]                                          │
    │     │                                                       │
    │     ▼                                                       │
    │  Call 3: "You are a WRITER..."                             │
    │          "Here's the analysis: [Analysis Output]"           │
    │     │                                                       │
    │     ▼                                                       │
    │  [Final Article]                                            │
    │                                                             │
    │  KEY INSIGHT: It's the SAME Claude model every time!       │
    │  The "agents" are just role-playing via prompts.           │
    └─────────────────────────────────────────────────────────────┘
    """)

    # Create our specialized "agents" (really just prompt templates)
    researcher = SpecializedAgent(
        name="Researcher",
        role="Expert Research Specialist",
        goal="Find accurate, specific facts and data. Cite sources when possible. Focus on quantity and accuracy of information.",
        client=client
    )

    analyst = SpecializedAgent(
        name="Analyst",
        role="Senior Data Analyst",
        goal="Identify patterns, draw insights, and find the deeper meaning in data. Focus on 'so what?' and implications.",
        client=client
    )

    writer = SpecializedAgent(
        name="Writer",
        role="Professional Content Writer",
        goal="Transform complex information into clear, engaging prose for a general audience. Focus on readability and flow.",
        client=client
    )

    results = []
    context = ""

    # Agent 1: Researcher
    print("\n" + "-"*60)
    print("🔬 AGENT 1: RESEARCHER")
    print("-"*60)
    print("Sending to LLM with researcher persona...")

    research_result = researcher.execute(
        f"Research the following topic thoroughly. Find at least 5 specific facts, statistics, or data points:\n\n{task}"
    )
    results.append(research_result)
    context = f"RESEARCH FINDINGS:\n{research_result.output}"

    print(f"✅ Researcher completed in {research_result.time_seconds:.1f}s")
    print(f"   Output length: {len(research_result.output)} chars")
    print(f"   Preview: {research_result.output[:200]}...")

    # Agent 2: Analyst
    print("\n" + "-"*60)
    print("📊 AGENT 2: ANALYST")
    print("-"*60)
    print("Sending to LLM with analyst persona + researcher's output...")

    analysis_result = analyst.execute(
        "Analyze these research findings. Identify patterns, implications, and key insights.",
        context=context
    )
    results.append(analysis_result)
    context += f"\n\nANALYSIS:\n{analysis_result.output}"

    print(f"✅ Analyst completed in {analysis_result.time_seconds:.1f}s")
    print(f"   Output length: {len(analysis_result.output)} chars")
    print(f"   Preview: {analysis_result.output[:200]}...")

    # Agent 3: Writer
    print("\n" + "-"*60)
    print("✍️ AGENT 3: WRITER")
    print("-"*60)
    print("Sending to LLM with writer persona + all previous context...")

    writer_result = writer.execute(
        "Write a clear, engaging summary (2-3 paragraphs) based on the research and analysis. Make it accessible to a general audience.",
        context=context
    )
    results.append(writer_result)

    print(f"✅ Writer completed in {writer_result.time_seconds:.1f}s")
    print(f"   Output length: {len(writer_result.output)} chars")

    # Compile final results
    total_time = sum(r.time_seconds for r in results)
    total_tokens = sum(r.tokens_used for r in results)

    return {
        "approach": "specialized_agents",
        "task": task,
        "agents": [
            {
                "name": r.agent_name,
                "role": r.role,
                "output": r.output,
                "time_seconds": r.time_seconds,
                "tokens_used": r.tokens_used
            }
            for r in results
        ],
        "final_output": writer_result.output,
        "total_time_seconds": total_time,
        "total_tokens": total_tokens,
        "api_calls": len(results)
    }


def demonstrate_specialized_agents():
    """Demonstrate the specialized agents approach."""

    print("="*60)
    print("SPECIALIZED AGENTS: Each Agent Has a Role")
    print("="*60)

    client = get_client()

    # Same task as monolithic for fair comparison
    task = """Investigate the impact of artificial intelligence on employment.
    I need to understand the current state, key statistics, and what
    experts predict for the future."""

    print(f"\nTask: {task[:80]}...")

    # Run the specialized agents
    result = run_specialized_agents(client, task)

    # Summary
    print("\n" + "="*60)
    print("THE SPECIALIZED APPROACH: Summary")
    print("="*60)

    print(f"""
WHAT HAPPENED:
1. Researcher agent gathered facts (focused prompt)
2. Analyst agent found patterns (received research as context)
3. Writer agent created prose (received everything as context)

STATISTICS:
- API calls made: {result['api_calls']}
- Total time: {result['total_time_seconds']:.1f}s
- Total tokens: {result['total_tokens']}

THE GOOD:
✅ Each agent has a FOCUSED role
✅ Specialized prompts → better quality per task
✅ Can redo just ONE agent if output is bad
✅ Clear debugging: which agent failed?
✅ Context builds naturally between agents

THE TRADE-OFFS:
⚠️ More API calls (3 vs 1)
⚠️ Slightly more tokens overall
⚠️ More orchestration code

UNDER THE HOOD - The "Multi-Agent" Truth:

    ┌──────────────────────────────────────────────────────┐
    │                                                      │
    │    "RESEARCHER"    "ANALYST"      "WRITER"          │
    │         │              │              │              │
    │         ▼              ▼              ▼              │
    │    ┌─────────────────────────────────────────┐      │
    │    │                                         │      │
    │    │              CLAUDE (ONE MODEL)         │      │
    │    │                                         │      │
    │    │  Called 3 times with different prompts  │      │
    │    │                                         │      │
    │    └─────────────────────────────────────────┘      │
    │                                                      │
    │  The "agents" are prompt templates, not separate    │
    │  AIs. The SAME model role-plays different personas. │
    │                                                      │
    └──────────────────────────────────────────────────────┘

WHY THIS WORKS:
1. Focused prompts → model concentrates on ONE thing
2. Role-playing → model adopts appropriate "voice"
3. Context passing → later agents build on earlier work
4. Separation → easier to test/debug each step

THE KEY INSIGHT:
"Multi-agent" systems are really "multi-prompt" systems.
The power comes from STRUCTURED PROMPTING, not multiple AIs.

→ Next: See 02-communication/ for how agents share information
""")

    # Show final output
    print("\n" + "="*60)
    print("FINAL OUTPUT (from Writer agent):")
    print("="*60)
    print(result["final_output"])

    # Save results
    with open("results/specialized_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\n\nResults saved to results/specialized_results.json")

    return result


if __name__ == "__main__":
    demonstrate_specialized_agents()