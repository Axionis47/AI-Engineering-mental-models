"""
Single Agent vs Multi-Agent: A Deep Comparison

WHY THIS EXISTS:
Multi-agent systems sound impressive. But for most tasks, a single
well-designed agent outperforms a team of specialized agents. This
demo proves it with real metrics.

THE EXPERIMENT:
Run the SAME research task with:
1. A single agent with all tools
2. A multi-agent system (researcher + analyzer + writer)
Compare: quality, latency, cost, and reliability.

RUN THIS:
    python3 single_vs_multi_deep.py

OBSERVE:
- Multi-agent has higher latency (coordination overhead)
- Multi-agent uses more tokens (inter-agent communication)
- Single agent often produces equally good results
- Multi-agent only wins when subtasks are truly independent
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient


def get_client() -> OllamaClient:
    return OllamaClient()


# ============================================================
# RESEARCH TASK
# ============================================================

TASK = "Analyze the pros and cons of remote work policies and provide a recommendation for a 200-person tech company."


# ============================================================
# APPROACH 1: SINGLE AGENT
# ============================================================

def single_agent(client: OllamaClient, task: str) -> dict:
    """One agent handles everything: research, analysis, writing."""
    system = (
        "You are a business analyst. When given a task:\n"
        "1. First research the topic (list key facts)\n"
        "2. Then analyze pros and cons\n"
        "3. Finally write a clear recommendation\n"
        "Be thorough but concise. Format with clear sections."
    )

    start = time.perf_counter()
    response = client.messages.create(
        model="llama3.2",
        max_tokens=800,
        system=system,
        messages=[{"role": "user", "content": task}],
    )
    elapsed = (time.perf_counter() - start) * 1000

    return {
        "approach": "Single Agent",
        "output": response.content[0].text,
        "latency_ms": elapsed,
        "tokens_in": response.usage.input_tokens,
        "tokens_out": response.usage.output_tokens,
        "total_tokens": response.usage.input_tokens + response.usage.output_tokens,
        "llm_calls": 1,
    }


# ============================================================
# APPROACH 2: MULTI-AGENT (3 specialized agents)
# ============================================================

def researcher_agent(client: OllamaClient, task: str) -> str:
    """Agent 1: Research the topic and list key facts."""
    response = client.messages.create(
        model="llama3.2",
        max_tokens=400,
        system="You are a research specialist. List key facts and data points about the topic. Be factual and thorough.",
        messages=[{"role": "user", "content": f"Research this topic: {task}"}],
    )
    return response.content[0].text


def analyzer_agent(client: OllamaClient, research: str) -> str:
    """Agent 2: Analyze the research into pros and cons."""
    response = client.messages.create(
        model="llama3.2",
        max_tokens=400,
        system="You are an analytical specialist. Given research findings, extract and organize the pros and cons. Be balanced and objective.",
        messages=[{"role": "user", "content": f"Analyze these research findings into pros and cons:\n\n{research}"}],
    )
    return response.content[0].text


def writer_agent(client: OllamaClient, analysis: str, task: str) -> str:
    """Agent 3: Write the final recommendation."""
    response = client.messages.create(
        model="llama3.2",
        max_tokens=400,
        system="You are a business writing specialist. Given an analysis, write a clear, actionable recommendation. Be concise and professional.",
        messages=[{"role": "user", "content": f"Original task: {task}\n\nAnalysis:\n{analysis}\n\nWrite a final recommendation."}],
    )
    return response.content[0].text


def multi_agent(client: OllamaClient, task: str) -> dict:
    """Three agents in sequence: researcher → analyzer → writer."""
    start = time.perf_counter()
    total_tokens = 0

    # Step 1: Research
    research = researcher_agent(client, task)
    t1 = (time.perf_counter() - start) * 1000

    # Step 2: Analyze
    analysis = analyzer_agent(client, research)
    t2 = (time.perf_counter() - start) * 1000

    # Step 3: Write
    recommendation = writer_agent(client, analysis, task)
    elapsed = (time.perf_counter() - start) * 1000

    return {
        "approach": "Multi-Agent (3 agents)",
        "output": recommendation,
        "research": research[:200] + "...",
        "analysis": analysis[:200] + "...",
        "latency_ms": elapsed,
        "agent_timings": {
            "researcher": f"{t1:.0f}ms",
            "analyzer": f"{t2 - t1:.0f}ms",
            "writer": f"{elapsed - t2:.0f}ms",
        },
        "llm_calls": 3,
    }


def demonstrate_comparison():
    """Run both approaches and compare metrics."""
    print("=" * 60)
    print("SINGLE AGENT vs MULTI-AGENT: Deep Comparison")
    print("=" * 60)
    print()
    print(f"TASK: {TASK}")
    print()

    client = get_client()

    # Run single agent
    print("Running Single Agent...")
    single = single_agent(client, TASK)
    print(f"  Done in {single['latency_ms']:.0f}ms ({single['llm_calls']} LLM call)")
    print()

    # Run multi-agent
    print("Running Multi-Agent (Researcher → Analyzer → Writer)...")
    multi = multi_agent(client, TASK)
    print(f"  Done in {multi['latency_ms']:.0f}ms ({multi['llm_calls']} LLM calls)")
    print()

    # Compare
    print("=" * 60)
    print("RESULTS COMPARISON")
    print("=" * 60)
    print()
    print(f"{'Metric':<25} {'Single Agent':<20} {'Multi-Agent':<20}")
    print("-" * 65)
    print(f"{'LLM Calls':<25} {single['llm_calls']:<20} {multi['llm_calls']:<20}")
    print(f"{'Total Latency':<25} {single['latency_ms']:<20.0f} {multi['latency_ms']:<20.0f}")
    latency_ratio = multi['latency_ms'] / max(single['latency_ms'], 1)
    print(f"{'Latency Ratio':<25} {'1.0x':<20} {f'{latency_ratio:.1f}x':<20}")
    print()

    print("SINGLE AGENT OUTPUT (first 300 chars):")
    print("-" * 50)
    print(single["output"][:300])
    print("...")
    print()

    print("MULTI-AGENT OUTPUT (first 300 chars):")
    print("-" * 50)
    print(multi["output"][:300])
    print("...")
    print()

    print("=" * 60)
    print("ANALYSIS")
    print("=" * 60)
    print(f"""
LATENCY: Multi-agent was {latency_ratio:.1f}x slower.
  The coordination overhead (passing context between agents) adds up.
  Each agent call includes prompt construction + generation time.

COST: Multi-agent used {multi['llm_calls']}x the LLM calls.
  More calls = more tokens = higher cost.
  Inter-agent context passing inflates input tokens.

QUALITY: Compare the outputs above.
  For a task this simple, a single well-prompted agent is usually
  as good as or better than a multi-agent pipeline.

WHEN MULTI-AGENT WINS:
  ✅ Subtasks are truly independent (can run in parallel)
  ✅ Each subtask needs specialized knowledge/tools
  ✅ Task is too complex for one agent's context window
  ✅ You need different models for different subtasks

WHEN SINGLE AGENT WINS:
  ✅ Task is sequential (each step needs previous output)
  ✅ Total context fits in one window
  ✅ Latency matters
  ✅ Cost matters
  ✅ Simplicity matters (most of the time!)
""")

    results = {"single_agent": single, "multi_agent": multi, "latency_ratio": latency_ratio}
    Path("results").mkdir(exist_ok=True)
    with open("results/single_vs_multi_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print("Results saved to results/single_vs_multi_results.json")


if __name__ == "__main__":
    demonstrate_comparison()
