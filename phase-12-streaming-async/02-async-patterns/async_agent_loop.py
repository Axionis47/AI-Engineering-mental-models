"""
Async Agent Loop: Running the Full Agent Cycle with asyncio

WHY THIS EXISTS:
A real agent loop has multiple phases: (1) understand the user request,
(2) decide which tools to call, (3) execute tools, (4) synthesize results
into a final answer. In a blocking agent, each phase waits for the previous
one. With asyncio, we can overlap independent operations -- specifically,
we can run independent tool calls concurrently AND offload blocking LLM
calls to a thread pool so the event loop stays responsive.

THE PROBLEM:
Blocking agent loops call the LLM synchronously and run tools sequentially.
If the agent needs 3 independent tools, it waits for each one before
starting the next. The LLM calls block the entire program -- no other
work can happen while waiting for Ollama to respond.

THE SOLUTION:
Use asyncio with concurrent.futures.ThreadPoolExecutor to:
  1. Run blocking LLM calls in a thread pool (non-blocking to the event loop)
  2. Run independent tool calls concurrently with asyncio.gather()
  3. Interleave phases so the total time is minimized

RUN THIS:
    python async_agent_loop.py

OBSERVE:
- The sync agent loop takes sum(all_durations)
- The async agent loop takes max(tool_durations) + llm_durations
- Independent tools overlap; dependent phases remain sequential
- The thread pool executor lets blocking Ollama calls play nice with asyncio
"""

from pathlib import Path
import sys
import json
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHASE_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE_ROOT) not in sys.path:
    sys.path.append(str(PHASE_ROOT))

from stream_utils import stream_generate, stream_generate_timed, blocking_generate


# ---------------------------------------------------------------------------
# Simulated tools (blocking I/O -- like real API calls)
# ---------------------------------------------------------------------------

def tool_web_search(query: str) -> dict:
    """Simulate a web search API call (2.0 seconds)."""
    time.sleep(2.0)
    return {
        "tool": "web_search",
        "query": query,
        "result": "Found 5 articles about '{}': patterns include SSE, WebSockets, and long-polling.".format(query),
    }


def tool_database_lookup(table: str) -> dict:
    """Simulate a database query (1.5 seconds)."""
    time.sleep(1.5)
    return {
        "tool": "database_lookup",
        "table": table,
        "result": "Retrieved 147 records from '{}': avg response_time=230ms, p99=890ms.".format(table),
    }


def tool_calculation(expression: str) -> dict:
    """Simulate a computation (0.5 seconds)."""
    time.sleep(0.5)
    return {
        "tool": "calculation",
        "expression": expression,
        "result": "Computed: {} = 42.7 (improvement factor: 2.3x).".format(expression),
    }


# ---------------------------------------------------------------------------
# Synchronous (blocking) agent loop -- the baseline
# ---------------------------------------------------------------------------

def sync_agent_loop(user_query: str) -> dict:
    """
    A fully synchronous agent loop. Every step blocks.

    Flow:
        1. Plan: LLM decides which tools to call (blocking)
        2. Execute: Run each tool one at a time (blocking, sequential)
        3. Synthesize: LLM generates final answer from tool results (blocking)

    Total time = plan_time + sum(tool_times) + synthesis_time
    """
    print("=" * 60)
    print("SYNCHRONOUS AGENT LOOP (Blocking)")
    print("=" * 60)
    print()
    print("  User query: " + user_query)
    print()

    overall_start = time.perf_counter()
    timeline = []

    # Phase 1: Planning (blocking LLM call)
    phase_start = time.perf_counter()
    print("  [PLAN] Calling LLM to decide which tools to use...", flush=True)
    plan_result = blocking_generate(
        prompt="Given this user question, list which tools you would use and why. Be brief (2 sentences): " + user_query,
        max_tokens=60,
    )
    phase_duration = time.perf_counter() - phase_start
    print("  [PLAN] Done in {:.2f}s".format(phase_duration))
    print("         Plan: " + plan_result["response"][:120] + "...")
    timeline.append({
        "phase": "plan",
        "duration": round(phase_duration, 3),
        "mode": "blocking_llm",
    })

    # Phase 2: Tool execution (sequential -- each waits for the previous)
    print()
    print("  [TOOLS] Executing tools SEQUENTIALLY...", flush=True)
    print()

    tool_start = time.perf_counter()

    print("    Starting web_search...", flush=True)
    t1_start = time.perf_counter()
    result1 = tool_web_search("async programming patterns")
    t1_dur = time.perf_counter() - t1_start
    print("    web_search done ({:.2f}s)".format(t1_dur))
    timeline.append({
        "phase": "tool_web_search",
        "duration": round(t1_dur, 3),
        "mode": "sequential",
    })

    print("    Starting database_lookup...", flush=True)
    t2_start = time.perf_counter()
    result2 = tool_database_lookup("performance_metrics")
    t2_dur = time.perf_counter() - t2_start
    print("    database_lookup done ({:.2f}s)".format(t2_dur))
    timeline.append({
        "phase": "tool_database_lookup",
        "duration": round(t2_dur, 3),
        "mode": "sequential",
    })

    print("    Starting calculation...", flush=True)
    t3_start = time.perf_counter()
    result3 = tool_calculation("avg(response_time) / baseline")
    t3_dur = time.perf_counter() - t3_start
    print("    calculation done ({:.2f}s)".format(t3_dur))
    timeline.append({
        "phase": "tool_calculation",
        "duration": round(t3_dur, 3),
        "mode": "sequential",
    })

    total_tool_time = time.perf_counter() - tool_start
    print()
    print("  [TOOLS] All tools done in {:.2f}s (sequential sum)".format(total_tool_time))

    # Phase 3: Synthesis (blocking LLM call)
    phase_start = time.perf_counter()
    print()
    print("  [SYNTHESIZE] Calling LLM with tool results...", flush=True)
    synthesis_prompt = (
        "User asked: " + user_query + "\n"
        "Tool results:\n"
        "- " + result1["result"] + "\n"
        "- " + result2["result"] + "\n"
        "- " + result3["result"] + "\n"
        "Summarize the findings in 2-3 sentences."
    )
    synthesis_result = blocking_generate(prompt=synthesis_prompt, max_tokens=80)
    phase_duration = time.perf_counter() - phase_start
    print("  [SYNTHESIZE] Done in {:.2f}s".format(phase_duration))
    print("               Answer: " + synthesis_result["response"][:150] + "...")
    timeline.append({
        "phase": "synthesize",
        "duration": round(phase_duration, 3),
        "mode": "blocking_llm",
    })

    overall_time = time.perf_counter() - overall_start
    print()
    print("  TOTAL TIME: {:.2f}s".format(overall_time))

    return {
        "mode": "synchronous",
        "total_time": round(overall_time, 3),
        "timeline": timeline,
        "answer": synthesis_result["response"][:200],
    }


# ---------------------------------------------------------------------------
# Async wrappers for blocking operations
# ---------------------------------------------------------------------------

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="agent")


async def async_generate(prompt: str, max_tokens: int = 60) -> dict:
    """
    Run a blocking Ollama generate call in a thread pool.

    WHY: Ollama HTTP API is synchronous. asyncio needs non-blocking
    coroutines. loop.run_in_executor() bridges this gap by running the
    blocking function in a separate thread while the event loop continues
    processing other coroutines.
    """
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(
        _executor,
        lambda: blocking_generate(prompt=prompt, max_tokens=max_tokens),
    )
    return result


async def async_tool_call(tool_func, *args) -> dict:
    """
    Run a blocking tool function in a thread pool.

    Same pattern as async_generate -- wrapping synchronous I/O so it
    plays nicely with the event loop.
    """
    loop = asyncio.get_event_loop()
    result = await loop.run_in_executor(_executor, tool_func, *args)
    return result


# ---------------------------------------------------------------------------
# Async agent loop -- the improved version
# ---------------------------------------------------------------------------

async def async_agent_loop(user_query: str) -> dict:
    """
    An async agent loop with concurrent tool execution.

    Flow:
        1. Plan: LLM decides which tools to call (in thread pool)
        2. Execute: Run ALL independent tools concurrently (asyncio.gather)
        3. Synthesize: LLM generates final answer (in thread pool)

    Total time = plan_time + max(tool_times) + synthesis_time
    """
    print("=" * 60)
    print("ASYNCHRONOUS AGENT LOOP (Concurrent Tools)")
    print("=" * 60)
    print()
    print("  User query: " + user_query)
    print()

    overall_start = time.perf_counter()
    timeline = []

    # Phase 1: Planning (LLM call in thread pool)
    phase_start = time.perf_counter()
    print("  [PLAN] Calling LLM (via thread pool)...", flush=True)
    plan_result = await async_generate(
        prompt="Given this user question, list which tools you would use and why. Be brief (2 sentences): " + user_query,
        max_tokens=60,
    )
    phase_duration = time.perf_counter() - phase_start
    print("  [PLAN] Done in {:.2f}s".format(phase_duration))
    print("         Plan: " + plan_result["response"][:120] + "...")
    timeline.append({
        "phase": "plan",
        "duration": round(phase_duration, 3),
        "mode": "async_llm",
    })

    # Phase 2: Tool execution (CONCURRENT with asyncio.gather)
    print()
    print("  [TOOLS] Executing tools CONCURRENTLY...", flush=True)
    print()
    tool_start = time.perf_counter()

    results = await asyncio.gather(
        async_tool_call(tool_web_search, "async programming patterns"),
        async_tool_call(tool_database_lookup, "performance_metrics"),
        async_tool_call(tool_calculation, "avg(response_time) / baseline"),
    )

    result1, result2, result3 = results
    total_tool_time = time.perf_counter() - tool_start

    print("    web_search:      " + result1["result"][:80] + "...")
    print("    database_lookup: " + result2["result"][:80] + "...")
    print("    calculation:     " + result3["result"][:80] + "...")
    print()
    print("  [TOOLS] All tools done in {:.2f}s (concurrent)".format(total_tool_time))

    timeline.append({
        "phase": "tools_concurrent",
        "duration": round(total_tool_time, 3),
        "mode": "asyncio.gather",
        "note": "All 3 tools ran concurrently",
    })

    # Phase 3: Synthesis (LLM call in thread pool)
    phase_start = time.perf_counter()
    print()
    print("  [SYNTHESIZE] Calling LLM (via thread pool)...", flush=True)
    synthesis_prompt = (
        "User asked: " + user_query + "\n"
        "Tool results:\n"
        "- " + result1["result"] + "\n"
        "- " + result2["result"] + "\n"
        "- " + result3["result"] + "\n"
        "Summarize the findings in 2-3 sentences."
    )
    synthesis_result = await async_generate(prompt=synthesis_prompt, max_tokens=80)
    phase_duration = time.perf_counter() - phase_start
    print("  [SYNTHESIZE] Done in {:.2f}s".format(phase_duration))
    print("               Answer: " + synthesis_result["response"][:150] + "...")
    timeline.append({
        "phase": "synthesize",
        "duration": round(phase_duration, 3),
        "mode": "async_llm",
    })

    overall_time = time.perf_counter() - overall_start
    print()
    print("  TOTAL TIME: {:.2f}s".format(overall_time))

    return {
        "mode": "asynchronous",
        "total_time": round(overall_time, 3),
        "timeline": timeline,
        "answer": synthesis_result["response"][:200],
    }


# ---------------------------------------------------------------------------
# Comparison runner
# ---------------------------------------------------------------------------

def demonstrate_async_agent_loop():
    """Run both sync and async agent loops and compare."""
    user_query = "What are the best async programming patterns and how do they improve performance?"

    sync_result = sync_agent_loop(user_query)
    print()
    print()
    async_result = asyncio.run(async_agent_loop(user_query))

    print()
    print("=" * 60)
    print("ASYNC AGENT LOOP: COMPARISON")
    print("=" * 60)

    sync_total = sync_result["total_time"]
    async_total = async_result["total_time"]
    speedup = sync_total / max(async_total, 0.001)

    print()
    print("    Agent Loop            Total Time     Tool Phase      Speedup")
    print("    ----------------------------------------------------------------")
    print("    Synchronous:          {:>8.2f}s      sequential       1.0x".format(sync_total))
    print("    Asynchronous:         {:>8.2f}s      concurrent       {:.1f}x".format(async_total, speedup))
    print()
    print("    TIMELINE COMPARISON:")
    print()
    print("    Synchronous:")
    print("    [plan LLM] -> [tool1] -> [tool2] -> [tool3] -> [synthesize LLM]")
    print("    |   ~2s   |    2.0s  |    1.5s  |    0.5s  |      ~2s        |")
    print("    Total: sum of everything = ~8s")
    print()
    print("    Asynchronous:")
    print("    [plan LLM] -> [tool1 |         ] -> [synthesize LLM]")
    print("                  [tool2 |         ]")
    print("                  [tool3 |         ]")
    print("    |   ~2s   |   max(2.0, 1.5, 0.5) = 2.0s  |      ~2s        |")
    print("    Total: plan + max(tools) + synthesis = ~6s")
    print()
    print("    WHERE THE SAVINGS COME FROM:")
    print()
    print("    1. Tool concurrency:")
    print("       - Sync: 2.0 + 1.5 + 0.5 = 4.0s")
    print("       - Async: max(2.0, 1.5, 0.5) = 2.0s")
    print("       - Saved: ~2.0s")
    print()
    print("    2. LLM calls in thread pool:")
    print("       - The event loop stays responsive during LLM calls")
    print("       - In a real app, UI can update, other requests handled")
    print()
    print("    3. The LLM calls themselves take the same time:")
    print("       - asyncio does NOT make LLM inference faster")
    print("       - It makes WAITING for it more efficient")
    print()
    print("    WHEN TO USE ASYNC AGENT LOOPS:")
    print("    - Multiple independent tool calls (gather them)")
    print("    - Web servers handling multiple agent requests")
    print("    - Any I/O-bound workflow with independent steps")
    print()
    print("    WHEN NOT TO USE:")
    print("    - Tools that depend on each other (tool B needs A result)")
    print("    - CPU-bound work (use multiprocessing instead)")
    print("    - Simple scripts with a single tool call")
    print()
    print("--> Next: Go to 03-event-driven/ for event-driven patterns.")
    print()

    results = {
        "sync": {"total_time": sync_total, "timeline": sync_result["timeline"]},
        "async": {"total_time": async_total, "timeline": async_result["timeline"]},
        "speedup": round(speedup, 2),
        "tool_time_sync": "sum(2.0, 1.5, 0.5) = 4.0s",
        "tool_time_async": "max(2.0, 1.5, 0.5) = 2.0s",
    }

    results_path = Path(__file__).parent / "results" / "async_agent_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to " + str(results_path))

    return results


if __name__ == "__main__":
    demonstrate_async_agent_loop()
