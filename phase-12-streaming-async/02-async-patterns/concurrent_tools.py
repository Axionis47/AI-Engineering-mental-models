"""
Concurrent Tool Execution: asyncio.gather() for Independent Tools

WHY THIS EXISTS:
Sequential tool execution wastes time when tools are independent.
This demo shows how asyncio.gather() runs them concurrently, reducing
total time from sum(durations) to max(durations).

THE SOLUTION:
Use asyncio.gather() to dispatch all independent tools at once.
They execute concurrently (using asyncio.sleep to simulate I/O-bound work).
Total time = max(tool_times) instead of sum(tool_times).

RUN THIS:
    python concurrent_tools.py

REQUIREMENTS:
    No external dependencies (uses asyncio from stdlib)

OBSERVE:
- All three tools start at nearly the same time
- Total time equals the LONGEST tool, not the sum
- The speedup is ~2x for this set of tools
- The timeline shows tools overlapping
"""

from pathlib import Path
import sys
import json
import time
import asyncio

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ---------------------------------------------------------------------------
# Async simulated tools (using asyncio.sleep instead of time.sleep)
# ---------------------------------------------------------------------------

async def tool_web_search(query: str, start_ref: float) -> dict:
    """Simulate a web search API call (2.0 seconds) -- async version."""
    tool_start = time.perf_counter() - start_ref
    print(f"  [{tool_start:>5.2f}s] web_search started", flush=True)
    await asyncio.sleep(2.0)
    tool_end = time.perf_counter() - start_ref
    print(f"  [{tool_end:>5.2f}s] web_search done", flush=True)
    return {
        "tool": "web_search",
        "query": query,
        "result": f"Found 5 articles about '{query}'",
        "start": round(tool_start, 3),
        "end": round(tool_end, 3),
        "duration": round(tool_end - tool_start, 3),
    }


async def tool_database_lookup(table: str, start_ref: float) -> dict:
    """Simulate a database query (1.5 seconds) -- async version."""
    tool_start = time.perf_counter() - start_ref
    print(f"  [{tool_start:>5.2f}s] database_lookup started", flush=True)
    await asyncio.sleep(1.5)
    tool_end = time.perf_counter() - start_ref
    print(f"  [{tool_end:>5.2f}s] database_lookup done", flush=True)
    return {
        "tool": "database_lookup",
        "table": table,
        "result": f"Retrieved 147 records from '{table}'",
        "start": round(tool_start, 3),
        "end": round(tool_end, 3),
        "duration": round(tool_end - tool_start, 3),
    }


async def tool_calculation(expression: str, start_ref: float) -> dict:
    """Simulate a computation (0.5 seconds) -- async version."""
    tool_start = time.perf_counter() - start_ref
    print(f"  [{tool_start:>5.2f}s] calculation started", flush=True)
    await asyncio.sleep(0.5)
    tool_end = time.perf_counter() - start_ref
    print(f"  [{tool_end:>5.2f}s] calculation done", flush=True)
    return {
        "tool": "calculation",
        "expression": expression,
        "result": f"Computed: {expression} = 42.7",
        "start": round(tool_start, 3),
        "end": round(tool_end, 3),
        "duration": round(tool_end - tool_start, 3),
    }


# ---------------------------------------------------------------------------
# Concurrent execution
# ---------------------------------------------------------------------------

async def run_tools_concurrently() -> dict:
    """Run all three tools concurrently with asyncio.gather()."""
    print("=" * 60)
    print("CONCURRENT TOOL EXECUTION (asyncio.gather)")
    print("=" * 60)
    print()
    print("Running 3 independent tools CONCURRENTLY...")
    print("Expected durations: web_search=2.0s, database=1.5s, calc=0.5s")
    print("Expected total: max(2.0, 1.5, 0.5) = 2.0s")
    print()

    start_ref = time.perf_counter()

    # This is the key: asyncio.gather() runs all three concurrently
    results = await asyncio.gather(
        tool_web_search("async programming patterns", start_ref),
        tool_database_lookup("performance_metrics", start_ref),
        tool_calculation("avg(response_time) / count(requests)", start_ref),
    )

    overall_time = time.perf_counter() - start_ref

    # Unpack results
    search_result, db_result, calc_result = results

    # --- Visualization ---
    print(f"\n{'='*60}")
    print("CONCURRENT TIMELINE")
    print("=" * 60)
    print()

    max_time = max(overall_time, 0.001)
    for r in results:
        name = r["tool"]
        start_pos = int(r["start"] / max_time * 40)
        dur_len = max(int(r["duration"] / max_time * 40), 1)
        bar = " " * start_pos + "#" * dur_len
        print(f"  {name:<20s} |{bar:<40s}| {r['duration']:.1f}s")

    print(f"  {'':20s} |{'.' * 40}|")
    print(f"  {'':20s}  0s{' ' * 34}{overall_time:.1f}s")

    # --- Comparison with sequential ---
    sequential_time = sum(r["duration"] for r in results)
    speedup = sequential_time / max(overall_time, 0.001)

    print(f"""
  RESULTS:
  --------
  Concurrent total:  {overall_time:.1f}s
  Sequential total:  {sequential_time:.1f}s (if run one at a time)
  Speedup:           {speedup:.1f}x

  Formula:
    Sequential = sum(2.0, 1.5, 0.5) = {sequential_time:.1f}s
    Concurrent = max(2.0, 1.5, 0.5) = {overall_time:.1f}s

  HOW IT WORKS:

    asyncio.gather() takes multiple coroutines and runs them
    in a single event loop. When one coroutine hits an "await"
    (like await asyncio.sleep or await network_call), the event
    loop switches to another coroutine. This means I/O-bound
    operations overlap instead of waiting.

    Key code:
        results = await asyncio.gather(
            tool_web_search(...),
            tool_database_lookup(...),
            tool_calculation(...),
        )

    All three tools start at t=0. The calculation finishes at
    t=0.5s, the database at t=1.5s, and the search at t=2.0s.
    Total wait: 2.0s (the longest tool).

  WHEN TO USE:
    - Tools that do NOT depend on each other's results
    - I/O-bound operations (network calls, database queries)
    - Any time you have multiple independent async operations

  WHEN NOT TO USE:
    - Tools where tool B needs tool A's output (use sequential)
    - CPU-bound operations (use multiprocessing instead)

--> Next: Run async_agent_loop.py for a full async agent loop.
""")

    # Save results
    output = {
        "execution_mode": "concurrent",
        "total_time": round(overall_time, 3),
        "sequential_equivalent": round(sequential_time, 3),
        "speedup": round(speedup, 2),
        "timeline": [
            {"tool": r["tool"], "start": r["start"], "end": r["end"], "duration": r["duration"]}
            for r in results
        ],
        "formula": "total = max(tool_times)",
    }

    results_path = Path(__file__).parent / "results" / "concurrent_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"Results saved to {results_path}")

    return output


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def demonstrate_concurrent_tools():
    """Wrapper to run the async function from a synchronous entry point."""
    return asyncio.run(run_tools_concurrently())


if __name__ == "__main__":
    demonstrate_concurrent_tools()
