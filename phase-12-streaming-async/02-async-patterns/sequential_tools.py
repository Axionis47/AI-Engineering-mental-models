"""
Sequential Tool Execution: The Unnecessary Wait

WHY THIS EXISTS:
When an agent needs multiple tools, the naive approach is to call them
one after another: tool 1 finishes, then tool 2 starts, then tool 3.
Total time = sum of all tool durations. But if the tools are independent
(they do not depend on each other's results), this is wasted time.

THE PROBLEM:
Three independent tools with durations 2.0s, 1.5s, and 0.5s:
  Sequential total = 2.0 + 1.5 + 0.5 = 4.0 seconds
The user waits 4 seconds when they could wait only 2 seconds.

RUN THIS:
    python sequential_tools.py

REQUIREMENTS:
    No external dependencies (uses time.sleep for simulation)

OBSERVE:
- Each tool starts only after the previous one finishes
- Total time is the SUM of all individual tool times
- The timeline shows tools running one after another
- Compare with concurrent_tools.py to see the speedup
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ---------------------------------------------------------------------------
# Simulated tools with realistic durations
# ---------------------------------------------------------------------------

def tool_web_search(query: str) -> dict:
    """Simulate a web search API call (2.0 seconds)."""
    start = time.perf_counter()
    time.sleep(2.0)
    elapsed = time.perf_counter() - start
    return {
        "tool": "web_search",
        "query": query,
        "result": f"Found 5 articles about '{query}'",
        "duration": round(elapsed, 3),
    }


def tool_database_lookup(table: str) -> dict:
    """Simulate a database query (1.5 seconds)."""
    start = time.perf_counter()
    time.sleep(1.5)
    elapsed = time.perf_counter() - start
    return {
        "tool": "database_lookup",
        "table": table,
        "result": f"Retrieved 147 records from '{table}'",
        "duration": round(elapsed, 3),
    }


def tool_calculation(expression: str) -> dict:
    """Simulate a computation (0.5 seconds)."""
    start = time.perf_counter()
    time.sleep(0.5)
    elapsed = time.perf_counter() - start
    return {
        "tool": "calculation",
        "expression": expression,
        "result": f"Computed: {expression} = 42.7",
        "duration": round(elapsed, 3),
    }


# ---------------------------------------------------------------------------
# Sequential execution
# ---------------------------------------------------------------------------

def run_tools_sequentially() -> dict:
    """Run all three tools one after another and measure total time."""
    print("=" * 60)
    print("SEQUENTIAL TOOL EXECUTION")
    print("=" * 60)
    print()
    print("Running 3 independent tools one after another...")
    print("Expected durations: web_search=2.0s, database=1.5s, calc=0.5s")
    print("Expected total: 2.0 + 1.5 + 0.5 = 4.0s")
    print()

    overall_start = time.perf_counter()
    timeline = []

    # Tool 1: Web search
    t1_offset = time.perf_counter() - overall_start
    print(f"  [{t1_offset:>5.1f}s] Starting web_search...", flush=True)
    result1 = tool_web_search("async programming patterns")
    t1_end = time.perf_counter() - overall_start
    print(f"  [{t1_end:>5.1f}s] web_search done ({result1['duration']:.1f}s)")
    timeline.append({
        "tool": "web_search",
        "start": round(t1_offset, 3),
        "end": round(t1_end, 3),
        "duration": result1["duration"],
    })

    # Tool 2: Database lookup
    t2_offset = time.perf_counter() - overall_start
    print(f"  [{t2_offset:>5.1f}s] Starting database_lookup...", flush=True)
    result2 = tool_database_lookup("performance_metrics")
    t2_end = time.perf_counter() - overall_start
    print(f"  [{t2_end:>5.1f}s] database_lookup done ({result2['duration']:.1f}s)")
    timeline.append({
        "tool": "database_lookup",
        "start": round(t2_offset, 3),
        "end": round(t2_end, 3),
        "duration": result2["duration"],
    })

    # Tool 3: Calculation
    t3_offset = time.perf_counter() - overall_start
    print(f"  [{t3_offset:>5.1f}s] Starting calculation...", flush=True)
    result3 = tool_calculation("avg(response_time) / count(requests)")
    t3_end = time.perf_counter() - overall_start
    print(f"  [{t3_end:>5.1f}s] calculation done ({result3['duration']:.1f}s)")
    timeline.append({
        "tool": "calculation",
        "start": round(t3_offset, 3),
        "end": round(t3_end, 3),
        "duration": result3["duration"],
    })

    overall_time = time.perf_counter() - overall_start

    # --- Visualization ---
    print(f"\n{'='*60}")
    print("SEQUENTIAL TIMELINE")
    print("=" * 60)
    print()

    max_time = max(overall_time, 0.001)
    for entry in timeline:
        name = entry["tool"]
        start_pos = int(entry["start"] / max_time * 40)
        dur_len = max(int(entry["duration"] / max_time * 40), 1)
        bar = " " * start_pos + "#" * dur_len
        print(f"  {name:<20s} |{bar:<40s}| {entry['duration']:.1f}s")

    print(f"  {'':20s} |{'.' * 40}|")
    print(f"  {'':20s}  0s{' ' * 34}{overall_time:.1f}s")

    print(f"""
  Total time: {overall_time:.1f}s
  Formula:    sum(2.0, 1.5, 0.5) = 4.0s (expected)
  Actual:     {overall_time:.1f}s

  NOTE: These tools are INDEPENDENT. None of them uses another's
  output. Yet we wait for each to finish before starting the next.
  This is wasted time.

--> Next: Run concurrent_tools.py to see asyncio.gather() fix this.
""")

    # Save results
    results = {
        "execution_mode": "sequential",
        "total_time": round(overall_time, 3),
        "timeline": timeline,
        "individual_times": {
            "web_search": result1["duration"],
            "database_lookup": result2["duration"],
            "calculation": result3["duration"],
        },
        "formula": "total = sum(tool_times)",
    }

    results_path = Path(__file__).parent / "results" / "sequential_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    return results


if __name__ == "__main__":
    run_tools_sequentially()
