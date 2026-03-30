"""
Under the Hood: What's REALLY Happening

WHY THIS EXISTS:
This reveals the complete truth about multi-agent systems.
We strip away all abstractions to show exactly what happens
at the API level when you run a "multi-agent" system.

UNDER THE HOOD:
This is the raw implementation - no classes, no frameworks,
just function calls showing exactly what every multi-agent
framework does behind the scenes.

RUN THIS:
    python3 under_the_hood.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Every "agent" is just an LLM call
- "Specialization" comes from prompts
- "Communication" is just context passing
- There's no magic, just structure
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

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

def reveal_the_truth():
    """
    This function shows EXACTLY what happens in multi-agent systems.

    No abstractions. No frameworks. Just the raw truth.
    """

    print("="*70)
    print("THE TRUTH ABOUT MULTI-AGENT SYSTEMS")
    print("="*70)

    print("""

    ╔══════════════════════════════════════════════════════════════════╗
    ║                                                                  ║
    ║  WHAT YOU THINK HAPPENS:                                        ║
    ║                                                                  ║
    ║    ┌────────┐    ┌────────┐    ┌────────┐                       ║
    ║    │ Agent1 │───▶│ Agent2 │───▶│ Agent3 │                       ║
    ║    │ (AI 1) │    │ (AI 2) │    │ (AI 3) │                       ║
    ║    └────────┘    └────────┘    └────────┘                       ║
    ║                                                                  ║
    ║    Three different AIs collaborating...                         ║
    ║                                                                  ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  WHAT ACTUALLY HAPPENS:                                         ║
    ║                                                                  ║
    ║    Call 1: "You are a researcher. Task: ..."                    ║
    ║       │                                                         ║
    ║       ▼                                                         ║
    ║    ┌──────────────────────────────────────┐                     ║
    ║    │                                      │                     ║
    ║    │           CLAUDE (ONE MODEL)         │                     ║
    ║    │                                      │                     ║
    ║    └──────────────────────────────────────┘                     ║
    ║       │                                                         ║
    ║       ▼                                                         ║
    ║    Call 2: "You are an analyst. Here's research: ..."           ║
    ║       │                                                         ║
    ║       ▼                                                         ║
    ║    ┌──────────────────────────────────────┐                     ║
    ║    │                                      │                     ║
    ║    │           CLAUDE (SAME MODEL)        │                     ║
    ║    │                                      │                     ║
    ║    └──────────────────────────────────────┘                     ║
    ║       │                                                         ║
    ║       ▼                                                         ║
    ║    Call 3: "You are a writer. Here's analysis: ..."             ║
    ║       │                                                         ║
    ║       ▼                                                         ║
    ║    ┌──────────────────────────────────────┐                     ║
    ║    │                                      │                     ║
    ║    │           CLAUDE (SAME MODEL AGAIN)  │                     ║
    ║    │                                      │                     ║
    ║    └──────────────────────────────────────┘                     ║
    ║                                                                  ║
    ║    ONE AI, called multiple times with different prompts!        ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝

    """)

    input("Press Enter to see the RAW implementation...\n")

    print("-"*70)
    print("THE RAW IMPLEMENTATION (No frameworks, no abstractions)")
    print("-"*70)

    client = get_client()
    task = "Analyze the benefits and risks of remote work"

    print(f"\nTask: {task}")
    print("\nWatch each API call happening in real-time...\n")

    # =================================================================
    # This is LITERALLY what every multi-agent framework does
    # =================================================================

    # Initialize our "shared memory" (it's just a dictionary)
    context = {}

    # ─────────────────────────────────────────────────────────────────
    # CALL 1: "Researcher Agent"
    # ─────────────────────────────────────────────────────────────────
    print("="*50)
    print("API CALL #1: 'Researcher Agent'")
    print("="*50)

    researcher_prompt = f"""You are a researcher. Find 3 key facts about: {task}
Be concise and factual."""

    print(f"\nPrompt being sent:\n{researcher_prompt}\n")
    print("Calling Claude API...")

    start = time.time()
    response1 = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": researcher_prompt}]
    )
    research_output = response1.content[0].text
    elapsed1 = time.time() - start

    context["research"] = research_output

    print(f"Response received in {elapsed1:.1f}s")
    print(f"\nResearcher output:\n{research_output[:300]}...\n")

    # ─────────────────────────────────────────────────────────────────
    # CALL 2: "Analyst Agent"
    # ─────────────────────────────────────────────────────────────────
    print("="*50)
    print("API CALL #2: 'Analyst Agent'")
    print("="*50)

    # Notice: We just pass the previous output as context
    analyst_prompt = f"""You are an analyst. Here's research to analyze:

{context['research']}

Identify 2 key patterns or insights. Be concise."""

    print(f"\nPrompt being sent:\n{analyst_prompt[:200]}...\n")
    print("Calling Claude API (SAME model, different prompt)...")

    start = time.time()
    response2 = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": analyst_prompt}]
    )
    analysis_output = response2.content[0].text
    elapsed2 = time.time() - start

    context["analysis"] = analysis_output

    print(f"Response received in {elapsed2:.1f}s")
    print(f"\nAnalyst output:\n{analysis_output[:300]}...\n")

    # ─────────────────────────────────────────────────────────────────
    # CALL 3: "Writer Agent"
    # ─────────────────────────────────────────────────────────────────
    print("="*50)
    print("API CALL #3: 'Writer Agent'")
    print("="*50)

    # Again: just passing previous outputs as context
    writer_prompt = f"""You are a writer. Create a 1-paragraph summary based on:

RESEARCH:
{context['research']}

ANALYSIS:
{context['analysis']}

Write for a general audience. Be engaging."""

    print(f"\nPrompt being sent:\n{writer_prompt[:200]}...\n")
    print("Calling Claude API (SAME model, different prompt)...")

    start = time.time()
    response3 = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{"role": "user", "content": writer_prompt}]
    )
    final_output = response3.content[0].text
    elapsed3 = time.time() - start

    print(f"Response received in {elapsed3:.1f}s")
    print(f"\nWriter output:\n{final_output}\n")

    # =================================================================
    # THE REVEAL
    # =================================================================
    print("="*70)
    print("THE COMPLETE PICTURE")
    print("="*70)

    total_time = elapsed1 + elapsed2 + elapsed3

    print(f"""

    ╔══════════════════════════════════════════════════════════════════╗
    ║                        WHAT JUST HAPPENED                        ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  API Calls Made: 3                                               ║
    ║  Model Used: claude-sonnet-4-20250514 (same every time)          ║
    ║  Total Time: {total_time:.1f}s                                            ║
    ║                                                                  ║
    ║  Call 1: "You are a researcher" → Research output               ║
    ║  Call 2: "You are an analyst" + research → Analysis output      ║
    ║  Call 3: "You are a writer" + all context → Final output        ║
    ║                                                                  ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  THE TRUTH:                                                      ║
    ║                                                                  ║
    ║  • "Multiple agents" = Multiple API calls                        ║
    ║  • "Agent specialization" = Different system prompts             ║
    ║  • "Agent communication" = Passing text between calls            ║
    ║  • "Orchestration" = Deciding which prompts to use when          ║
    ║                                                                  ║
    ║  THERE IS NO MAGIC. IT'S JUST STRUCTURED PROMPTING.             ║
    ║                                                                  ║
    ╠══════════════════════════════════════════════════════════════════╣
    ║                                                                  ║
    ║  WHAT FRAMEWORKS ADD:                                            ║
    ║                                                                  ║
    ║  • Abstractions (Agent classes, Team classes)                    ║
    ║  • Convenience (automatic context passing)                       ║
    ║  • Patterns (sequential, parallel, hierarchical)                 ║
    ║  • Error handling (retries, fallbacks)                           ║
    ║                                                                  ║
    ║  But underneath? It's ALWAYS this: LLM calls with prompts.      ║
    ║                                                                  ║
    ╚══════════════════════════════════════════════════════════════════╝

    """)

    # Show the "framework" version
    print("="*70)
    print("FRAMEWORK VS RAW: SIDE BY SIDE")
    print("="*70)

    print("""

    FRAMEWORK CODE (e.g., CrewAI):
    ─────────────────────────────
    researcher = Agent(role="Researcher", goal="Find facts")
    analyst = Agent(role="Analyst", goal="Find patterns")
    writer = Agent(role="Writer", goal="Write summary")

    crew = Crew(agents=[researcher, analyst, writer])
    result = crew.kickoff(task="Analyze remote work")


    WHAT IT ACTUALLY DOES:
    ─────────────────────────────
    response1 = llm("You are a researcher. " + task)
    response2 = llm("You are an analyst. " + response1)
    response3 = llm("You are a writer. " + response1 + response2)

    return response3


    THE FRAMEWORK IS A CONVENIENCE LAYER, NOT MAGIC.

    Understanding this lets you:
    1. Debug multi-agent systems (check the prompts!)
    2. Optimize costs (fewer agents = fewer API calls)
    3. Build custom systems without heavy dependencies
    4. Know when frameworks help vs add complexity

    """)

    # Save the demonstration results
    result = {
        "demonstration": "under_the_hood",
        "task": task,
        "api_calls": [
            {"agent": "researcher", "time_seconds": elapsed1, "output_length": len(research_output)},
            {"agent": "analyst", "time_seconds": elapsed2, "output_length": len(analysis_output)},
            {"agent": "writer", "time_seconds": elapsed3, "output_length": len(final_output)}
        ],
        "context_accumulated": context,
        "final_output": final_output,
        "total_time_seconds": total_time,
        "key_insight": "Multi-agent = Multiple LLM calls with different prompts. Same model every time."
    }

    results_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(results_dir, "..", "results", "under_the_hood_results.json")

    with open(results_path, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nResults saved to results/under_the_hood_results.json")

    return result


if __name__ == "__main__":
    reveal_the_truth()