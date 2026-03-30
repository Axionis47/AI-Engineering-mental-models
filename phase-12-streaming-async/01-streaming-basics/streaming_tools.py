"""
Streaming with Tool Use: Interleaving Thinking, Tools, and Answers

WHY THIS EXISTS:
Real agents do not just generate text. They think, call tools, and then
generate a final answer. With blocking calls, the user sees nothing during
any of these phases. With streaming + tool interleaving, the user sees:
  1. "Thinking..." with streamed reasoning tokens
  2. "Calling tool X..." with a visible pause for execution
  3. Final answer tokens streaming in

THE SOLUTION:
Stream the "thinking" phase, pause visibly for tool execution (simulated
with time.sleep), then stream the "answer" phase. The user sees activity
at every stage instead of one long silence.

RUN THIS:
    python streaming_tools.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Phase 1: Thinking tokens stream in real time
- Phase 2: Tool execution shows visible progress
- Phase 3: Final answer tokens stream in real time
- The user is never left in silence
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHASE_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE_ROOT) not in sys.path:
    sys.path.append(str(PHASE_ROOT))

from stream_utils import stream_generate


# ---------------------------------------------------------------------------
# Simulated tools (each takes a different amount of time)
# ---------------------------------------------------------------------------

def tool_web_search(query: str) -> str:
    """Simulate a web search that takes 1.5 seconds."""
    time.sleep(1.5)
    return f"Search results for '{query}': Found 3 relevant articles about AI streaming patterns."


def tool_calculator(expression: str) -> str:
    """Simulate a calculation that takes 0.5 seconds."""
    time.sleep(0.5)
    return f"Calculation result: {expression} = 42"


def tool_database_lookup(table: str) -> str:
    """Simulate a database query that takes 1.0 second."""
    time.sleep(1.0)
    return f"Database results from '{table}': 147 records found, avg response time 230ms."


# ---------------------------------------------------------------------------
# Streaming with tool interleaving
# ---------------------------------------------------------------------------

def demonstrate_streaming_tools():
    """Show how streaming interleaves with tool execution."""
    print("=" * 60)
    print("STREAMING WITH TOOLS: Think, Act, Answer")
    print("=" * 60)

    # --- Part 1: Fully blocking (the problem) ---
    print("\n--- SCENARIO: Blocking agent (the problem) ---")
    print("  User asks: 'Search for AI streaming patterns and calculate metrics'\n")
    print("  [User sees NOTHING during this entire sequence]\n")

    blocking_start = time.perf_counter()

    # Simulate: think (LLM call), tool 1, tool 2, answer (LLM call)
    print("  ... thinking (blocking LLM call) ...")
    time.sleep(1.0)  # Simulate thinking time
    thinking_result = "I need to search for information and do a calculation."

    print("  ... calling web_search (blocking) ...")
    search_result = tool_web_search("AI streaming patterns")

    print("  ... calling calculator (blocking) ...")
    calc_result = tool_calculator("response_time / num_requests")

    print("  ... generating answer (blocking LLM call) ...")
    time.sleep(1.0)  # Simulate answer generation
    answer = "Based on my research, AI streaming patterns improve UX by 3x."

    blocking_total = time.perf_counter() - blocking_start

    print(f"\n  Full response appeared after {blocking_total:.1f}s of silence:")
    print(f"  '{answer}'")
    print(f"  Dead silence time: {blocking_total:.1f}s (100%)")

    # --- Part 2: Streaming with tool interleaving (the solution) ---
    print(f"\n{'='*60}")
    print("--- SCENARIO: Streaming agent (the solution) ---")
    print("  Same request, but now with streaming and visible progress\n")

    streaming_start = time.perf_counter()
    timeline = []

    # Phase 1: Stream the thinking
    print("  [THINKING] ", end="", flush=True)
    phase1_start = time.perf_counter()
    token_count = 0
    for token in stream_generate(
        prompt="You need to search for AI streaming patterns and calculate performance metrics. What tools will you use and why? Be brief, 2 sentences.",
        max_tokens=60,
    ):
        print(token, end="", flush=True)
        token_count += 1
    phase1_time = time.perf_counter() - phase1_start
    timeline.append({"phase": "thinking", "duration": round(phase1_time, 3), "tokens": token_count})
    print()

    # Phase 2: Tool calls with visible progress
    print("\n  [TOOL CALL] web_search('AI streaming patterns')", flush=True)
    print("  ", end="", flush=True)
    tool1_start = time.perf_counter()
    # Show a simple progress indicator during tool execution
    for dot in range(6):
        print(".", end="", flush=True)
        time.sleep(0.25)
    search_result = tool_web_search("")  # Already slept above; simulate minimal
    time.sleep(0)  # Tool already ran via dots
    tool1_time = time.perf_counter() - tool1_start
    print(f" done ({tool1_time:.1f}s)")
    print(f"  Result: Found 3 relevant articles about AI streaming patterns.")
    timeline.append({"phase": "tool_web_search", "duration": round(tool1_time, 3)})

    print("\n  [TOOL CALL] calculator('response_time / num_requests')", flush=True)
    print("  ", end="", flush=True)
    tool2_start = time.perf_counter()
    for dot in range(3):
        print(".", end="", flush=True)
        time.sleep(0.17)
    tool2_time = time.perf_counter() - tool2_start
    print(f" done ({tool2_time:.1f}s)")
    print(f"  Result: calculation = 42")
    timeline.append({"phase": "tool_calculator", "duration": round(tool2_time, 3)})

    # Phase 3: Stream the final answer
    print("\n  [ANSWER] ", end="", flush=True)
    phase3_start = time.perf_counter()
    answer_tokens = 0
    for token in stream_generate(
        prompt="Based on search results about AI streaming patterns and a calculation showing 42ms average response time, summarize the findings in 2-3 sentences.",
        max_tokens=80,
    ):
        print(token, end="", flush=True)
        answer_tokens += 1
    phase3_time = time.perf_counter() - phase3_start
    timeline.append({"phase": "answer", "duration": round(phase3_time, 3), "tokens": answer_tokens})
    print()

    streaming_total = time.perf_counter() - streaming_start

    # --- Comparison ---
    print(f"\n{'='*60}")
    print("STREAMING + TOOLS COMPARISON")
    print("=" * 60)

    print(f"""
    Approach            Dead Silence      Total Time
    -------------------------------------------------------
    Blocking:           {blocking_total:>6.1f}s (100%)     {blocking_total:.1f}s
    Streaming + Tools:  0.0s   (0%)       {streaming_total:.1f}s

    Timeline (streaming agent):
    """)

    cumulative = 0.0
    for entry in timeline:
        phase = entry["phase"]
        dur = entry["duration"]
        bar_width = int(dur / max(streaming_total, 0.001) * 30)
        bar = "#" * max(bar_width, 1)
        tokens_info = f" ({entry.get('tokens', '-')} tokens)" if "tokens" in entry else ""
        print(f"    {phase:<20s} {dur:>5.1f}s |{bar}|{tokens_info}")
        cumulative += dur

    # --- Analysis ---
    print(f"""
WHAT CHANGED:

    Instead of one long silence, the user sees three distinct phases:

    1. THINKING (streamed)
       - Reasoning tokens appear in real time
       - User sees the agent is working and WHAT it is thinking

    2. TOOL CALLS (with progress indicators)
       - Each tool call is announced before it runs
       - Progress dots show the tool is executing
       - Results are displayed when ready

    3. ANSWER (streamed)
       - Final answer tokens stream in real time
       - User reads along as the answer forms

    The total time may be similar, but the PERCEIVED experience
    is completely different. The user is never left wondering
    "is it broken?"

--> Next: Go to 02-async-patterns/ to learn how to run tools concurrently.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "streaming_tools_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump({
            "blocking_total_time": round(blocking_total, 3),
            "streaming_total_time": round(streaming_total, 3),
            "timeline": timeline,
            "dead_silence_blocking": f"{blocking_total:.1f}s",
            "dead_silence_streaming": "0.0s",
        }, f, indent=2)
    print(f"Results saved to {results_path}")

    return timeline


if __name__ == "__main__":
    demonstrate_streaming_tools()
