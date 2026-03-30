"""
Naive Agent: Blocking Everything, Telling Nothing

WHY THIS EXISTS:
This is the baseline -- the worst possible user experience for an agent.
Every phase blocks. The user sees nothing until the entire pipeline
finishes. No streaming, no progress, no callbacks. Just silence.

This file exists so you can FEEL the problem before seeing the solution
in realtime_agent.py. Run this first, then run realtime_agent.py, and
the difference will be visceral.

THE PROBLEM:
The user sends a query and gets... silence. For 10+ seconds. They have
no idea if the agent is working, broken, or frozen. When the response
finally appears, it arrives as a wall of text all at once.

RUN THIS:
    python naive_agent.py

OBSERVE:
- The terminal sits empty during the entire execution
- You have no idea what the agent is doing or how long it will take
- All output appears at once at the end -- a wall of text
- Dead silence percentage: 100%
- Compare with realtime_agent.py to see every pattern applied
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

from stream_utils import stream_generate, stream_generate_timed, blocking_generate


# ---------------------------------------------------------------------------
# Simulated tools (blocking)
# ---------------------------------------------------------------------------

def tool_web_search(query: str) -> str:
    """Simulate web search (2.0 seconds of silence)."""
    time.sleep(2.0)
    return f"Found 5 articles about \'{query}\': SSE, WebSockets, long-polling patterns."


def tool_database_lookup(table: str) -> str:
    """Simulate database query (1.5 seconds of silence)."""
    time.sleep(1.5)
    return f"Retrieved 147 records from \'{table}\': avg=230ms, p99=890ms."


def tool_calculator(expression: str) -> str:
    """Simulate calculation (0.5 seconds of silence)."""
    time.sleep(0.5)
    return f"Result: {expression} = 42.7"


# ---------------------------------------------------------------------------
# Naive blocking agent
# ---------------------------------------------------------------------------

def naive_agent(query: str) -> dict:
    """
    A completely blocking agent. No streaming, no async, no callbacks.

    Every phase blocks the main thread:
    1. Planning: Blocking LLM call (user sees nothing)
    2. Tool 1: Blocking execution (user sees nothing)
    3. Tool 2: Blocking execution (user sees nothing)
    4. Tool 3: Blocking execution (user sees nothing)
    5. Synthesis: Blocking LLM call (user sees nothing)

    Total dead silence = 100% of execution time.
    """
    print("=" * 60)
    print("NAIVE AGENT: Blocking Everything, Telling Nothing")
    print("=" * 60)
    print(f"\n  User query: {query}")
    print(f"\n  [Everything below this line is silence until the end]")
    print(f"  {'.' * 56}")
    print()

    overall_start = time.perf_counter()
    timeline = []

    # Phase 1: Planning (blocking LLM call -- user sees NOTHING)
    phase_start = time.perf_counter()
    plan_result = blocking_generate(
        prompt=f"What tools should I use to answer: {query}? Be brief.",
        max_tokens=60,
    )
    phase_dur = time.perf_counter() - phase_start
    timeline.append({"phase": "planning", "duration": round(phase_dur, 3)})

    # Phase 2: Tool calls (sequential, blocking -- user sees NOTHING)
    phase_start = time.perf_counter()
    search_result = tool_web_search("async programming patterns")
    t1_dur = time.perf_counter() - phase_start
    timeline.append({"phase": "web_search", "duration": round(t1_dur, 3)})

    phase_start = time.perf_counter()
    db_result = tool_database_lookup("performance_metrics")
    t2_dur = time.perf_counter() - phase_start
    timeline.append({"phase": "database_lookup", "duration": round(t2_dur, 3)})

    phase_start = time.perf_counter()
    calc_result = tool_calculator("avg(latency) / baseline")
    t3_dur = time.perf_counter() - phase_start
    timeline.append({"phase": "calculator", "duration": round(t3_dur, 3)})

    # Phase 3: Synthesis (blocking LLM call -- user sees NOTHING)
    phase_start = time.perf_counter()
    synthesis_prompt = (
        f"User asked: {query}\n"
        f"Search: {search_result}\n"
        f"Database: {db_result}\n"
        f"Calculation: {calc_result}\n"
        f"Provide a comprehensive answer in 3-4 sentences."
    )
    answer_result = blocking_generate(prompt=synthesis_prompt, max_tokens=120)
    phase_dur = time.perf_counter() - phase_start
    timeline.append({"phase": "synthesis", "duration": round(phase_dur, 3)})

    overall_time = time.perf_counter() - overall_start

    # --- NOW the user finally sees something ---
    print(f"  {'.' * 56}")
    print(f"  [Silence ended after {overall_time:.1f} seconds]\n")

    print("  PLAN:")
    print(f"    {plan_result['response'][:200]}")

    print("\n  TOOL RESULTS:")
    print(f"    Search:     {search_result[:80]}")
    print(f"    Database:   {db_result[:80]}")
    print(f"    Calculator: {calc_result[:80]}")

    print("\n  ANSWER:")
    print(f"    {answer_result['response'][:300]}")

    print(f"\n  {'='*56}")
    print("  TIMING BREAKDOWN")
    print(f"  {'='*56}")

    for entry in timeline:
        bar_len = int(entry["duration"] / max(overall_time, 0.001) * 30)
        bar = "#" * max(bar_len, 1)
        print(f"    {entry['phase']:<20s} {entry['duration']:>5.2f}s |{bar}|")

    print(f"\n    TOTAL:               {overall_time:.2f}s")
    print(f"    Dead silence:        {overall_time:.2f}s (100%)")
    print(f"    User feedback:       0.00s (0%)")

    print("""
    THE USER EXPERIENCE:

    t=0                                              t=end
    |................... SILENCE ......................|WALL OF TEXT|

    Problems:
    1. User has NO IDEA if the agent is working or broken
    2. After ~3 seconds, user assumes something is wrong
    3. All output arrives at once -- overwhelming, not readable
    4. No way to cancel or redirect if the agent is off track
    5. Feels slow even if the actual computation is fast

--> Next: Run realtime_agent.py to see all patterns combined.
--> Then: Run progress_tracking.py for real-time progress UI.
""")

    # Save results
    results = {
        "mode": "naive_blocking",
        "total_time": round(overall_time, 3),
        "dead_silence": round(overall_time, 3),
        "dead_silence_pct": 100.0,
        "timeline": timeline,
    }

    results_path = Path(__file__).parent / "results" / "naive_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    return results


if __name__ == "__main__":
    naive_agent("What async patterns improve agent response times?")
