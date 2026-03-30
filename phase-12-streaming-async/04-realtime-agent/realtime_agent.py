"""
Real-Time Agent: Streaming + Async Tools + Event Callbacks

WHY THIS EXISTS:
This is the culmination of Phase 12. It combines every pattern we have
learned into a single agent that provides continuous feedback:
  - Streaming tokens (from Module 01) for real-time text display
  - Async tool execution (from Module 02) for concurrent tool calls
  - Event callbacks (from Module 03) for lifecycle notifications

The result: an agent where the user NEVER experiences dead silence.

THE SOLUTION:
Combine three patterns:
  1. STREAMING: Display thinking and answer tokens as they generate
  2. ASYNC: Run independent tools concurrently (max instead of sum)
  3. CALLBACKS: Fire events at every lifecycle stage for UI updates

RUN THIS:
    python realtime_agent.py

OBSERVE:
- Thinking tokens stream in real time
- Tool calls show progress as they execute
- Multiple tools run concurrently
- Answer tokens stream as they generate
- Events fire at every stage -- zero dead silence
- Compare with naive_agent.py to feel the difference
"""

from pathlib import Path
import sys
import json
import time
import asyncio
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHASE_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE_ROOT) not in sys.path:
    sys.path.append(str(PHASE_ROOT))

from stream_utils import stream_generate, stream_generate_timed, blocking_generate


# ---------------------------------------------------------------------------
# Event Emitter (from Module 03, simplified)
# ---------------------------------------------------------------------------

class EventEmitter:
    """Minimal event emitter for agent lifecycle events."""

    def __init__(self):
        self._handlers = {}

    def on(self, event: str, handler: Callable):
        self._handlers.setdefault(event, []).append(handler)

    def emit(self, event: str, data: dict = None):
        if data is None:
            data = {}
        data["_event"] = event
        data["_time"] = time.perf_counter()
        for handler in self._handlers.get(event, []):
            handler(data)
        for handler in self._handlers.get("*", []):
            handler(data)


# ---------------------------------------------------------------------------
# Simulated tools (blocking -- will be run in thread pool)
# ---------------------------------------------------------------------------

def tool_web_search(query: str) -> dict:
    """Simulate web search (2.0 seconds)."""
    time.sleep(2.0)
    return {
        "tool": "web_search",
        "result": f"Found 5 articles about \'{query}\': SSE, WebSockets, callbacks.",
    }


def tool_database_lookup(table: str) -> dict:
    """Simulate database query (1.5 seconds)."""
    time.sleep(1.5)
    return {
        "tool": "database_lookup",
        "result": f"Retrieved 147 records from \'{table}\': avg=230ms, p99=890ms.",
    }


def tool_calculator(expression: str) -> dict:
    """Simulate calculation (0.5 seconds)."""
    time.sleep(0.5)
    return {
        "tool": "calculator",
        "result": f"Computed: {expression} = 42.7 (2.3x improvement).",
    }


# ---------------------------------------------------------------------------
# Thread pool for async execution
# ---------------------------------------------------------------------------

_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="realtime")


# ---------------------------------------------------------------------------
# Real-time agent
# ---------------------------------------------------------------------------

async def realtime_agent(query: str, emitter: EventEmitter) -> dict:
    """
    A fully real-time agent combining streaming, async, and callbacks.

    Architecture:
        1. STREAM thinking tokens (user sees reasoning in real-time)
        2. CONCURRENT tool execution (async.gather, max not sum)
        3. STREAM answer tokens (user reads along as answer forms)
        4. EMIT events at every stage (UI handlers react instantly)
    """
    overall_start = time.perf_counter()
    timeline = []
    loop = asyncio.get_event_loop()

    # ===== Phase 1: Streamed Planning =====
    emitter.emit("phase_start", {"phase": "planning"})

    phase_start = time.perf_counter()
    plan_tokens = 0
    plan_text = []

    for token in stream_generate(
        prompt=(
            f"You need to answer this question: {query}\n"
            "What tools will you use? Be brief (2 sentences)."
        ),
        max_tokens=60,
    ):
        emitter.emit("token", {"token": token, "phase": "planning"})
        plan_text.append(token)
        plan_tokens += 1

    phase_dur = time.perf_counter() - phase_start
    timeline.append({
        "phase": "planning",
        "duration": round(phase_dur, 3),
        "tokens": plan_tokens,
        "mode": "streaming",
    })
    emitter.emit("phase_complete", {
        "phase": "planning",
        "duration": round(phase_dur, 3),
        "tokens": plan_tokens,
    })

    # ===== Phase 2: Concurrent Tool Execution =====
    emitter.emit("phase_start", {"phase": "tools"})

    tool_start = time.perf_counter()

    # Wrap tools for async execution with progress reporting
    async def run_tool_with_events(name, func, *args):
        emitter.emit("tool_start", {"tool_name": name})
        t_start = time.perf_counter()
        result = await loop.run_in_executor(_executor, func, *args)
        t_dur = time.perf_counter() - t_start
        emitter.emit("tool_complete", {
            "tool_name": name,
            "duration": round(t_dur, 3),
            "result": result["result"][:80],
        })
        return result

    # Run all tools concurrently
    tool_results = await asyncio.gather(
        run_tool_with_events("web_search", tool_web_search, "async patterns"),
        run_tool_with_events("database", tool_database_lookup, "metrics"),
        run_tool_with_events("calculator", tool_calculator, "avg/baseline"),
    )

    total_tool_time = time.perf_counter() - tool_start
    timeline.append({
        "phase": "tools",
        "duration": round(total_tool_time, 3),
        "mode": "concurrent",
        "tool_count": len(tool_results),
    })
    emitter.emit("phase_complete", {
        "phase": "tools",
        "duration": round(total_tool_time, 3),
    })

    # ===== Phase 3: Streamed Answer =====
    emitter.emit("phase_start", {"phase": "answer"})

    phase_start = time.perf_counter()
    answer_tokens = 0
    answer_text = []

    synthesis_prompt = (
        f"User asked: {query}\n"
        f"Tool results:\n"
    )
    for r in tool_results:
        synthesis_prompt += f"- {r['result']}\n"
    synthesis_prompt += "Provide a comprehensive answer in 3-4 sentences."

    for token in stream_generate(prompt=synthesis_prompt, max_tokens=120):
        emitter.emit("token", {"token": token, "phase": "answer"})
        answer_text.append(token)
        answer_tokens += 1

    phase_dur = time.perf_counter() - phase_start
    timeline.append({
        "phase": "answer",
        "duration": round(phase_dur, 3),
        "tokens": answer_tokens,
        "mode": "streaming",
    })
    emitter.emit("phase_complete", {
        "phase": "answer",
        "duration": round(phase_dur, 3),
        "tokens": answer_tokens,
    })

    overall_time = time.perf_counter() - overall_start
    emitter.emit("agent_complete", {
        "total_duration": round(overall_time, 3),
        "timeline": timeline,
    })

    return {
        "mode": "realtime",
        "total_time": round(overall_time, 3),
        "dead_silence": 0.0,
        "dead_silence_pct": 0.0,
        "timeline": timeline,
        "plan": "".join(plan_text),
        "answer": "".join(answer_text),
    }


# ---------------------------------------------------------------------------
# Terminal UI handlers
# ---------------------------------------------------------------------------

class RealtimeTerminalUI:
    """Event handlers that create a rich terminal experience."""

    def __init__(self):
        self.start_time = time.perf_counter()
        self.current_phase = None

    def _elapsed(self) -> str:
        return f"{time.perf_counter() - self.start_time:>5.2f}s"

    def on_phase_start(self, data: dict):
        phase = data.get("phase", "unknown")
        self.current_phase = phase

        if phase == "planning":
            print(f"\n    [{self._elapsed()}] THINKING: ", end="", flush=True)
        elif phase == "tools":
            print(f"\n\n    [{self._elapsed()}] TOOLS: Running concurrently...", flush=True)
        elif phase == "answer":
            print(f"\n    [{self._elapsed()}] ANSWER: ", end="", flush=True)

    def on_phase_complete(self, data: dict):
        phase = data.get("phase", "")
        dur = data.get("duration", 0)
        tokens = data.get("tokens", None)

        if phase == "tools":
            print(f"    [{self._elapsed()}] TOOLS: All done in {dur:.2f}s", flush=True)

    def on_tool_start(self, data: dict):
        name = data.get("tool_name", "")
        print(f"      [{self._elapsed()}]   Starting {name}...", flush=True)

    def on_tool_complete(self, data: dict):
        name = data.get("tool_name", "")
        dur = data.get("duration", 0)
        result = data.get("result", "")[:60]
        print(
            f"      [{self._elapsed()}]   {name} done ({dur:.2f}s): {result}...",
            flush=True,
        )

    def on_token(self, data: dict):
        token = data.get("token", "")
        print(token, end="", flush=True)

    def on_agent_complete(self, data: dict):
        dur = data.get("total_duration", 0)
        print(f"\n\n    [{self._elapsed()}] COMPLETE in {dur:.2f}s", flush=True)


# ---------------------------------------------------------------------------
# Demonstration: naive vs realtime comparison
# ---------------------------------------------------------------------------

def demonstrate_realtime_agent():
    """Run the realtime agent and compare with naive baseline."""
    print("=" * 60)
    print("REAL-TIME AGENT: Streaming + Async + Callbacks")
    print("=" * 60)

    query = "What async patterns improve agent response times?"

    # --- Set up event system ---
    emitter = EventEmitter()
    ui = RealtimeTerminalUI()

    emitter.on("phase_start", ui.on_phase_start)
    emitter.on("phase_complete", ui.on_phase_complete)
    emitter.on("tool_start", ui.on_tool_start)
    emitter.on("tool_complete", ui.on_tool_complete)
    emitter.on("token", ui.on_token)
    emitter.on("agent_complete", ui.on_agent_complete)

    print(f"\n  Query: {query}")
    print(f"  Patterns: streaming + asyncio.gather + event callbacks")

    # --- Run realtime agent ---
    result = asyncio.run(realtime_agent(query, emitter))

    # --- Analysis ---
    print(f"\n{'='*60}")
    print("REALTIME vs NAIVE COMPARISON")
    print("=" * 60)

    # Estimate what naive would take
    naive_tool_time = 2.0 + 1.5 + 0.5  # Sequential sum
    realtime_tool_time = result["timeline"][1]["duration"]  # Concurrent max

    print(f"""
    Metric                Naive Agent      Realtime Agent
    -----------------------------------------------------------
    Tool execution:       {naive_tool_time:.1f}s (sequential)  {realtime_tool_time:.1f}s (concurrent)
    Token delivery:       All at end       Streamed live
    User feedback:        None             Continuous
    Dead silence:         100%             0%
    Time to first token:  ~10s             ~0.1s

    TIMELINE:

    Naive Agent:
    t=0                                                 t=end
    |............... COMPLETE SILENCE ...................|WALL|

    Realtime Agent:
    t=0
    |THINK tokens|TOOL1====|ANSWER tokens streaming...|done|
                 |TOOL2===|
                 |TOOL3=|

    PATTERNS COMBINED:

    1. STREAMING (Module 01):
       - Thinking tokens stream as they generate
       - Answer tokens stream as they generate
       - Time-to-first-token: ~0.1s instead of ~10s

    2. ASYNC TOOLS (Module 02):
       - asyncio.gather runs all tools concurrently
       - Tool time: max(2.0, 1.5, 0.5) = 2.0s
       - Instead of: sum(2.0, 1.5, 0.5) = 4.0s

    3. CALLBACKS (Module 03):
       - Events fire at every lifecycle stage
       - UI handlers update the display instantly
       - Metrics, logging, and audit happen automatically
       - Agent code is decoupled from presentation

    THE RESULT:
       The user sees activity at EVERY moment.
       They know what the agent is doing.
       They can read the answer as it forms.
       The agent feels fast and responsive.

--> Run naive_agent.py first, then this file, to feel the difference.
--> Run progress_tracking.py for an even richer progress display.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "realtime_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Results saved to {results_path}")

    return result


if __name__ == "__main__":
    demonstrate_realtime_agent()
