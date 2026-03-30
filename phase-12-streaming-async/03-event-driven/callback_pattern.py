"""
Callback Pattern: Event-Driven Agent Lifecycle

WHY THIS EXISTS:
When an agent executes, many things happen: planning starts, tools are
called, tokens are generated, errors occur. Without callbacks, the only
way to know about these events is to wait for the entire process to
finish. With callbacks, external code can react to each event as it
happens -- updating a UI, logging metrics, or triggering side effects.

THE PROBLEM:
A monolithic agent function does everything internally. External code
(UI, logging, monitoring) cannot observe individual steps. You either
get the full result at the end, or nothing.

THE SOLUTION:
An event emitter pattern where:
  1. The agent emits named events at each lifecycle stage
  2. External code registers handlers (callbacks) for events it cares about
  3. Handlers fire synchronously when events occur
  4. Multiple handlers can listen to the same event

This is the Observer pattern applied to agent execution.

RUN THIS:
    python callback_pattern.py

OBSERVE:
- Events fire at the exact moment they occur (no polling, no delay)
- Multiple handlers can react to the same event
- The agent code is decoupled from UI/logging/monitoring concerns
- Adding new behaviors requires zero changes to the agent
"""

from pathlib import Path
import sys
import json
import time
from typing import Callable, Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHASE_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE_ROOT) not in sys.path:
    sys.path.append(str(PHASE_ROOT))

from stream_utils import stream_generate, stream_generate_timed, blocking_generate


# ---------------------------------------------------------------------------
# Event Emitter: The core pattern
# ---------------------------------------------------------------------------

class AgentEventEmitter:
    """
    A simple event emitter for agent lifecycle events.

    This implements the Observer pattern:
    - Subjects (agents) emit events
    - Observers (handlers) react to events
    - Subjects and observers are decoupled

    Events are strings like "plan_start", "tool_call", "token", etc.
    Handlers are functions that receive an event data dict.
    """

    def __init__(self):
        self._handlers: dict[str, list[Callable]] = {}
        self._event_log: list[dict] = []

    def on(self, event: str, handler: Callable[[dict], None]):
        """
        Register a handler for an event.

        Args:
            event: Event name (e.g., "plan_start", "tool_call")
            handler: Function to call when event fires. Receives event data dict.
        """
        self._handlers.setdefault(event, []).append(handler)

    def emit(self, event: str, data: dict = None):
        """
        Emit an event, calling all registered handlers.

        Args:
            event: Event name
            data: Event payload dict (passed to all handlers)
        """
        if data is None:
            data = {}

        # Add metadata
        data["_event"] = event
        data["_timestamp"] = time.perf_counter()

        # Log the event
        self._event_log.append({
            "event": event,
            "time": data["_timestamp"],
            "data": {k: v for k, v in data.items() if not k.startswith("_")},
        })

        # Call all handlers for this event
        for handler in self._handlers.get(event, []):
            handler(data)

        # Also call wildcard handlers (registered with "*")
        for handler in self._handlers.get("*", []):
            handler(data)

    def get_event_log(self) -> list:
        """Return the full event log."""
        return self._event_log

    def handler_count(self, event: str = None) -> int:
        """Count handlers for a specific event, or all events."""
        if event:
            return len(self._handlers.get(event, []))
        return sum(len(h) for h in self._handlers.values())


# ---------------------------------------------------------------------------
# Example handlers (observers)
# ---------------------------------------------------------------------------

class TerminalUI:
    """Handler that displays events in the terminal."""

    def __init__(self, start_time: float):
        self.start_time = start_time

    def on_plan_start(self, data: dict):
        elapsed = time.perf_counter() - self.start_time
        print(f"    [{elapsed:>5.2f}s] [UI] Planning started...", flush=True)

    def on_plan_complete(self, data: dict):
        elapsed = time.perf_counter() - self.start_time
        plan = data.get("plan", "")[:80]
        print(f"    [{elapsed:>5.2f}s] [UI] Plan ready: {plan}...", flush=True)

    def on_tool_start(self, data: dict):
        elapsed = time.perf_counter() - self.start_time
        tool = data.get("tool_name", "unknown")
        print(f"    [{elapsed:>5.2f}s] [UI] Calling tool: {tool}", flush=True)

    def on_tool_complete(self, data: dict):
        elapsed = time.perf_counter() - self.start_time
        tool = data.get("tool_name", "unknown")
        dur = data.get("duration", 0)
        print(f"    [{elapsed:>5.2f}s] [UI] Tool done: {tool} ({dur:.2f}s)", flush=True)

    def on_token(self, data: dict):
        token = data.get("token", "")
        print(token, end="", flush=True)

    def on_answer_start(self, data: dict):
        elapsed = time.perf_counter() - self.start_time
        print(f"    [{elapsed:>5.2f}s] [UI] Answer: ", end="", flush=True)

    def on_answer_complete(self, data: dict):
        elapsed = time.perf_counter() - self.start_time
        print(f"\n    [{elapsed:>5.2f}s] [UI] Answer complete.", flush=True)

    def on_error(self, data: dict):
        elapsed = time.perf_counter() - self.start_time
        error = data.get("error", "unknown error")
        print(f"    [{elapsed:>5.2f}s] [UI] ERROR: {error}", flush=True)


class MetricsCollector:
    """Handler that collects timing metrics."""

    def __init__(self):
        self.metrics = {
            "plan_duration": None,
            "tool_durations": {},
            "total_tokens": 0,
            "total_duration": None,
        }
        self._phase_starts = {}

    def on_plan_start(self, data: dict):
        self._phase_starts["plan"] = time.perf_counter()

    def on_plan_complete(self, data: dict):
        start = self._phase_starts.get("plan", time.perf_counter())
        self.metrics["plan_duration"] = round(time.perf_counter() - start, 3)

    def on_tool_start(self, data: dict):
        tool = data.get("tool_name", "unknown")
        self._phase_starts[f"tool_{tool}"] = time.perf_counter()

    def on_tool_complete(self, data: dict):
        tool = data.get("tool_name", "unknown")
        start = self._phase_starts.get(f"tool_{tool}", time.perf_counter())
        self.metrics["tool_durations"][tool] = round(time.perf_counter() - start, 3)

    def on_token(self, data: dict):
        self.metrics["total_tokens"] += 1

    def on_complete(self, data: dict):
        self.metrics["total_duration"] = data.get("total_duration")

    def get_report(self) -> dict:
        return self.metrics


class AuditLogger:
    """Handler that creates an audit trail."""

    def __init__(self):
        self.log = []

    def on_any_event(self, data: dict):
        self.log.append({
            "event": data.get("_event", "unknown"),
            "time": round(data.get("_timestamp", 0), 4),
            "keys": [k for k in data.keys() if not k.startswith("_")],
        })

    def get_log(self) -> list:
        return self.log


# ---------------------------------------------------------------------------
# Agent with event emission
# ---------------------------------------------------------------------------

def run_agent_with_events(emitter: AgentEventEmitter, query: str) -> dict:
    """
    An agent that emits events at each lifecycle stage.

    The agent itself does not know about UI, logging, or metrics.
    It just emits events. Handlers decide what to do with them.
    """
    overall_start = time.perf_counter()

    # Phase 1: Planning
    emitter.emit("plan_start", {"query": query})
    plan_result = blocking_generate(
        prompt=f"What tools would you use to answer: {query}? List them briefly.",
        max_tokens=50,
    )
    emitter.emit("plan_complete", {"plan": plan_result["response"]})

    # Phase 2: Tool execution
    tools = [
        ("web_search", 1.5),
        ("database_lookup", 1.0),
        ("calculator", 0.5),
    ]

    tool_results = []
    for tool_name, duration in tools:
        emitter.emit("tool_start", {"tool_name": tool_name})
        time.sleep(duration)  # Simulate tool execution
        result = f"{tool_name} returned relevant data"
        tool_results.append(result)
        emitter.emit("tool_complete", {
            "tool_name": tool_name,
            "result": result,
            "duration": duration,
        })

    # Phase 3: Generate answer (with streaming tokens)
    emitter.emit("answer_start", {})
    token_count = 0
    for token in stream_generate(
        prompt=f"Based on tool results, briefly answer: {query}",
        max_tokens=60,
    ):
        emitter.emit("token", {"token": token})
        token_count += 1
    emitter.emit("answer_complete", {"token_count": token_count})

    total_duration = time.perf_counter() - overall_start
    emitter.emit("complete", {"total_duration": round(total_duration, 3)})

    return {"total_duration": round(total_duration, 3)}


# ---------------------------------------------------------------------------
# Demonstration
# ---------------------------------------------------------------------------

def demonstrate_callbacks():
    """Show event-driven agent execution with multiple handlers."""
    print("=" * 60)
    print("CALLBACK PATTERN: Event-Driven Agent Lifecycle")
    print("=" * 60)

    # --- Part 1: Set up the event emitter and handlers ---
    print("\n  Setting up event handlers...\n")

    emitter = AgentEventEmitter()
    start_time = time.perf_counter()

    # Handler 1: Terminal UI
    ui = TerminalUI(start_time)
    emitter.on("plan_start", ui.on_plan_start)
    emitter.on("plan_complete", ui.on_plan_complete)
    emitter.on("tool_start", ui.on_tool_start)
    emitter.on("tool_complete", ui.on_tool_complete)
    emitter.on("answer_start", ui.on_answer_start)
    emitter.on("token", ui.on_token)
    emitter.on("answer_complete", ui.on_answer_complete)
    emitter.on("error", ui.on_error)

    # Handler 2: Metrics collector
    metrics = MetricsCollector()
    emitter.on("plan_start", metrics.on_plan_start)
    emitter.on("plan_complete", metrics.on_plan_complete)
    emitter.on("tool_start", metrics.on_tool_start)
    emitter.on("tool_complete", metrics.on_tool_complete)
    emitter.on("token", metrics.on_token)
    emitter.on("complete", metrics.on_complete)

    # Handler 3: Audit logger (uses wildcard)
    audit = AuditLogger()
    emitter.on("*", audit.on_any_event)

    total_handlers = emitter.handler_count()
    print(f"  Registered {total_handlers} handlers across all events.\n")

    # --- Part 2: Run the agent ---
    print("  " + "-" * 56)
    print("  AGENT EXECUTION (with event callbacks)")
    print("  " + "-" * 56)
    print()

    query = "What async patterns improve agent performance?"
    result = run_agent_with_events(emitter, query)

    # --- Part 3: Show collected data ---
    print(f"\n  {'='*56}")
    print("  METRICS (collected by MetricsCollector handler)")
    print(f"  {'='*56}")

    report = metrics.get_report()
    print(f"\n    Plan duration:    {report['plan_duration']}s")
    for tool, dur in report["tool_durations"].items():
        print(f"    Tool {tool}: {dur}s")
    print(f"    Total tokens:     {report['total_tokens']}")
    print(f"    Total duration:   {report['total_duration']}s")

    print(f"\n  {'='*56}")
    print("  AUDIT LOG (collected by AuditLogger handler)")
    print(f"  {'='*56}\n")

    audit_log = audit.get_log()
    for entry in audit_log[:10]:
        print(f"    {entry['event']:<25s} keys={entry['keys']}")
    if len(audit_log) > 10:
        print(f"    ... ({len(audit_log) - 10} more events)")

    # --- Part 4: Analysis ---
    print(f"\n{'='*60}")
    print("CALLBACK PATTERN: ANALYSIS")
    print("=" * 60)

    print("""
    HOW IT WORKS:

    1. AgentEventEmitter holds a dict of event -> [handlers]
    2. Agent calls emitter.emit("event_name", data) at each stage
    3. All registered handlers for that event fire immediately
    4. Handlers are decoupled from the agent -- they can be added,
       removed, or changed without modifying agent code

    THE KEY PATTERN:

        emitter = AgentEventEmitter()

        # Register handlers (Observer pattern)
        emitter.on("tool_start", ui.on_tool_start)
        emitter.on("tool_start", metrics.on_tool_start)
        emitter.on("*", audit.on_any_event)

        # Agent emits events (Subject)
        emitter.emit("tool_start", {"tool_name": "search"})
        # -> ui.on_tool_start fires
        # -> metrics.on_tool_start fires
        # -> audit.on_any_event fires

    WHY THIS IS BETTER THAN POLLING:

    1. ZERO DELAY: Handlers fire at the exact moment events occur
    2. ZERO WASTE: No checking for changes that have not happened
    3. COMPOSABLE: Add new handlers without changing agent code
    4. TESTABLE: Test handlers independently with synthetic events
    5. EXTENSIBLE: Need logging? Add a handler. Need metrics? Add another.

    REAL-WORLD USES:

    - Update a web UI when tools complete
    - Log agent decisions for debugging
    - Collect latency metrics for monitoring
    - Trigger alerts on errors
    - Stream tokens to a chat interface

--> Next: Go to 04-realtime-agent/ to combine all patterns.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "callback_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump({
            "total_handlers": total_handlers,
            "events_emitted": len(audit_log),
            "metrics": report,
            "audit_log_sample": audit_log[:10],
        }, f, indent=2, default=str)
    print(f"Results saved to {results_path}")

    return result


if __name__ == "__main__":
    demonstrate_callbacks()
