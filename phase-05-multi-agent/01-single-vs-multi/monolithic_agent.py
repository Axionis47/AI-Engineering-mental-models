"""
Monolithic Agent: One Agent Does Everything

WHY THIS EXISTS:
This demonstrates what happens when a single agent tries to handle
a complex, multi-faceted task. We'll see both the approach and its limitations.

UNDER THE HOOD:
A monolithic agent is a single LLM call with a massive prompt trying to
handle research, analysis, AND writing all at once.

RUN THIS:
    python3 monolithic_agent.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- How a single agent handles multiple responsibilities
- Where context gets confused
- Why this works for simple tasks but struggles with complex ones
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

def monolithic_agent(client: OllamaClient, task: str) -> dict:
    """
    A single agent that tries to do everything.

    UNDER THE HOOD:
    This is ONE LLM call with a prompt that asks for multiple things:
    1. Research the topic
    2. Analyze the findings
    3. Write a summary

    The LLM must context-switch between different "modes" within a single response.
    """

    print("\n" + "="*60)
    print("UNDER THE HOOD: What's happening in the monolithic agent")
    print("="*60)
    print("""
    ┌─────────────────────────────────────────────────────────┐
    │                   SINGLE LLM CALL                       │
    │                                                         │
    │  Prompt: "You are an expert researcher, analyst, AND    │
    │          writer. Do ALL of the following:               │
    │          1. Research [topic]                            │
    │          2. Analyze findings                            │
    │          3. Write a summary"                            │
    │                                                         │
    │  Problems:                                              │
    │  - Context switching within one response                │
    │  - Can't specialize prompts per task                    │
    │  - All-or-nothing: if one part fails, restart all      │
    │  - Hard to know which "phase" went wrong               │
    └─────────────────────────────────────────────────────────┘
    """)

    # The monolithic prompt - one agent doing everything
    prompt = f"""You are an expert who combines research, analysis, and writing skills.

TASK: {task}

You must complete ALL of the following in a single response:

## PHASE 1: RESEARCH
Identify and list the key facts and information about this topic.
Include at least 5 specific data points or facts.

## PHASE 2: ANALYSIS
Analyze the information you gathered:
- What patterns do you see?
- What are the implications?
- What are the key insights?

## PHASE 3: WRITING
Write a clear, engaging summary (2-3 paragraphs) that synthesizes
your research and analysis for a general audience.

Provide your complete response with all three phases clearly labeled."""

    print("\nSending prompt to LLM...")
    print(f"Prompt length: {len(prompt)} characters")

    start_time = time.time()

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )

    elapsed = time.time() - start_time

    result = {
        "approach": "monolithic",
        "task": task,
        "prompt_length": len(prompt),
        "response": response.content[0].text,
        "time_seconds": elapsed,
        "api_calls": 1,
        "tokens_used": response.usage.input_tokens + response.usage.output_tokens
    }

    return result


def analyze_monolithic_response(result: dict):
    """Analyze what the monolithic agent produced."""

    print("\n" + "="*60)
    print("ANALYZING THE MONOLITHIC RESPONSE")
    print("="*60)

    response = result["response"]

    # Check if all phases are present
    has_research = "PHASE 1" in response or "RESEARCH" in response.upper()
    has_analysis = "PHASE 2" in response or "ANALYSIS" in response.upper()
    has_writing = "PHASE 3" in response or "WRITING" in response.upper() or "SUMMARY" in response.upper()

    print(f"""
Response Statistics:
- Total length: {len(response)} characters
- API calls made: {result['api_calls']}
- Time taken: {result['time_seconds']:.2f}s
- Tokens used: {result['tokens_used']}

Phase Detection:
- Research section found: {'✅' if has_research else '❌'}
- Analysis section found: {'✅' if has_analysis else '❌'}
- Writing section found: {'✅' if has_writing else '❌'}
""")

    # Show a preview
    print("Response Preview (first 800 chars):")
    print("-" * 40)
    print(response[:800])
    if len(response) > 800:
        print("...")
    print("-" * 40)

    return {
        "has_research": has_research,
        "has_analysis": has_analysis,
        "has_writing": has_writing,
        "response_length": len(response)
    }


def demonstrate_monolithic():
    """Demonstrate the monolithic agent approach."""

    print("="*60)
    print("MONOLITHIC AGENT: One Agent Does Everything")
    print("="*60)

    client = get_client()

    # A complex task that requires multiple skills
    task = """Investigate the impact of artificial intelligence on employment.
    I need to understand the current state, key statistics, and what
    experts predict for the future."""

    print(f"\nTask: {task[:80]}...")

    # Run the monolithic agent
    result = monolithic_agent(client, task)

    # Analyze the response
    analysis = analyze_monolithic_response(result)

    # Summary
    print("\n" + "="*60)
    print("THE MONOLITHIC APPROACH: Summary")
    print("="*60)
    print(f"""
WHAT HAPPENED:
1. We sent ONE prompt asking the LLM to research, analyze, AND write
2. The LLM tried to do everything in a single response
3. Result: {analysis['response_length']} characters in {result['time_seconds']:.1f}s

THE GOOD:
✅ Simple - just one API call
✅ Fast - no coordination overhead
✅ Works for straightforward tasks

THE PROBLEMS:
❌ No specialization - same prompt tries to do everything
❌ Context blending - research facts mix with analysis opinions
❌ All-or-nothing - can't redo just the writing if it's bad
❌ Hard to debug - which "phase" went wrong?
❌ Prompt bloat - instructions for all tasks in one prompt

UNDER THE HOOD - What's Really Happening:

    User Task
        │
        ▼
    ┌─────────────────────────────────────────┐
    │            SINGLE LLM CALL              │
    │                                         │
    │  System: "You are researcher + analyst  │
    │          + writer..."                   │
    │                                         │
    │  The LLM must:                         │
    │  1. Pretend to research (from memory)  │
    │  2. Switch to analyst mode             │
    │  3. Switch to writer mode              │
    │  4. All in one response                │
    │                                         │
    └─────────────────────────────────────────┘
        │
        ▼
    Complete Response (all phases mixed)

THE KEY INSIGHT:
The LLM isn't actually "switching modes" - it's predicting
what a research-then-analysis-then-writing response looks like.
This works, but loses the benefits of focused, specialized prompts.

→ Next: Run specialized_agents.py to see how splitting helps
""")

    # Save results
    with open("results/monolithic_results.json", "w") as f:
        json.dump({
            **result,
            "analysis": analysis
        }, f, indent=2)

    print("\nResults saved to results/monolithic_results.json")

    return result


if __name__ == "__main__":
    demonstrate_monolithic()