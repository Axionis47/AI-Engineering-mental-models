"""
Polling Pattern: The Wasteful Way to Check for Updates

WHY THIS EXISTS:
Before we learn efficient event-driven patterns, we need to understand
the naive approach: polling. Polling means the client repeatedly asks
"is there anything new?" at fixed intervals. It works, but it wastes
resources -- most polls return "no change" and consume network/CPU
for nothing.

THE PROBLEM:
A client wants to know when an agent finishes a task. Without push
notifications, it must keep asking. If the poll interval is too long,
updates feel delayed. If too short, resources are wasted. There is no
good interval -- polling is fundamentally the wrong architecture.

RUN THIS:
    python polling_pattern.py

OBSERVE:
- Most poll requests return "no change" (wasted work)
- The client cannot react faster than its poll interval
- Shorter intervals waste more resources for marginal improvement
- Compare with sse_server.py and callback_pattern.py for better approaches
"""

from pathlib import Path
import sys
import json
import time
import threading

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHASE_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE_ROOT) not in sys.path:
    sys.path.append(str(PHASE_ROOT))

from stream_utils import stream_generate, stream_generate_timed, blocking_generate


# ---------------------------------------------------------------------------
# Simulated server-side agent task
# ---------------------------------------------------------------------------

class AgentTaskServer:
    """
    Simulates a server running an agent task in the background.

    The task progresses through phases over time. The client has no way
    to know about progress except by polling the status endpoint.
    """

    def __init__(self):
        self.status = "pending"
        self.progress = 0.0
        self.result = None
        self.updates = []
        self._start_time = None

    def start_task(self, query: str):
        """Start the agent task in a background thread."""
        self._start_time = time.perf_counter()
        self.status = "running"
        self.updates.append({
            "time": 0.0,
            "status": "running",
            "message": "Task started",
        })

        def run_task():
            # Phase 1: Planning (1.5s)
            time.sleep(0.8)
            self.progress = 0.2
            self.updates.append({
                "time": round(time.perf_counter() - self._start_time, 3),
                "status": "running",
                "message": "Planning complete",
            })

            # Phase 2: Tool execution (2.0s)
            time.sleep(1.0)
            self.progress = 0.5
            self.updates.append({
                "time": round(time.perf_counter() - self._start_time, 3),
                "status": "running",
                "message": "Tool 1 complete",
            })

            time.sleep(0.7)
            self.progress = 0.7
            self.updates.append({
                "time": round(time.perf_counter() - self._start_time, 3),
                "status": "running",
                "message": "Tool 2 complete",
            })

            # Phase 3: Synthesis (1.0s)
            time.sleep(1.0)
            self.progress = 1.0
            self.status = "complete"
            self.result = f"Analysis of \'{query}\' complete: found 3 key patterns."
            self.updates.append({
                "time": round(time.perf_counter() - self._start_time, 3),
                "status": "complete",
                "message": "Task complete",
            })

        thread = threading.Thread(target=run_task, daemon=True)
        thread.start()

    def get_status(self) -> dict:
        """
        The polling endpoint. Returns current status.

        In a real system, this would be an HTTP GET /api/task/{id}/status.
        Each call costs network round-trip + server processing, even when
        nothing has changed.
        """
        return {
            "status": self.status,
            "progress": self.progress,
            "result": self.result,
        }


# ---------------------------------------------------------------------------
# Polling client
# ---------------------------------------------------------------------------

def poll_for_completion(server: AgentTaskServer, interval: float) -> dict:
    """
    Poll the server at fixed intervals until the task is complete.

    This is the naive approach. Count how many polls are wasted
    (return the same status as before).
    """
    polls = []
    total_polls = 0
    wasted_polls = 0
    last_status = None
    start = time.perf_counter()

    while True:
        # Poll the server
        status = server.get_status()
        total_polls += 1
        elapsed = time.perf_counter() - start

        # Check if this poll provided new information
        current_key = (status["status"], status["progress"])
        if current_key == last_status:
            wasted_polls += 1
            poll_type = "WASTED"
        else:
            poll_type = "USEFUL"
            last_status = current_key

        polls.append({
            "poll_num": total_polls,
            "time": round(elapsed, 3),
            "status": status["status"],
            "progress": status["progress"],
            "type": poll_type,
        })

        print(
            f"    Poll #{total_polls:>3d} [{elapsed:>5.2f}s] "
            f"status={status['status']:<10s} "
            f"progress={status['progress']:>5.1%} "
            f"-- {poll_type}",
            flush=True,
        )

        if status["status"] == "complete":
            break

        time.sleep(interval)

    total_time = time.perf_counter() - start

    return {
        "interval": interval,
        "total_polls": total_polls,
        "wasted_polls": wasted_polls,
        "useful_polls": total_polls - wasted_polls,
        "waste_ratio": round(wasted_polls / max(total_polls, 1), 3),
        "total_time": round(total_time, 3),
        "polls": polls,
    }


# ---------------------------------------------------------------------------
# Demonstration: Compare different poll intervals
# ---------------------------------------------------------------------------

def demonstrate_polling():
    """Show how polling wastes resources at different intervals."""
    print("=" * 60)
    print("POLLING PATTERN: The Wasteful Way to Check for Updates")
    print("=" * 60)

    intervals = [0.1, 0.5, 1.0]
    results = []

    for interval in intervals:
        print(f"\n{'='*60}")
        print(f"POLLING INTERVAL: {interval}s")
        print("=" * 60)
        print(f"  Task takes ~3.5s. Polling every {interval}s.\n")

        server = AgentTaskServer()
        server.start_task("async programming patterns")

        result = poll_for_completion(server, interval)
        results.append(result)

        print(f"\n  Summary:")
        print(f"    Total polls:  {result['total_polls']}")
        print(f"    Useful polls: {result['useful_polls']}")
        print(f"    Wasted polls: {result['wasted_polls']}")
        print(f"    Waste ratio:  {result['waste_ratio']:.1%}")
        print(f"    Total time:   {result['total_time']:.2f}s")

        # Brief pause between tests
        time.sleep(0.5)

    # --- Comparison ---
    print(f"\n{'='*60}")
    print("POLLING COMPARISON")
    print("=" * 60)

    print(f"""
    Interval    Polls    Wasted    Waste%    Detection Lag
    ----------------------------------------------------------""")
    for r in results:
        lag = r["interval"]
        print(
            f"    {r['interval']:>5.1f}s    "
            f"{r['total_polls']:>5d}    "
            f"{r['wasted_polls']:>6d}    "
            f"{r['waste_ratio']:>5.0%}     "
            f"up to {lag:.1f}s"
        )

    print(f"""
    THE FUNDAMENTAL PROBLEM WITH POLLING:

    1. WASTE: Most polls return "no change"
       - At 0.1s interval: ~90% of polls are wasted
       - Each wasted poll costs network + CPU + memory

    2. LATENCY: Updates are delayed by up to one interval
       - 1.0s interval = up to 1.0s delay before client knows
       - Shorter interval = less lag but MORE waste

    3. NO GOOD INTERVAL EXISTS:
       - Short interval (0.1s): Low lag, high waste
       - Long interval (1.0s): Low waste, high lag
       - You cannot win. The architecture is wrong.

    4. SCALING:
       - 100 clients polling at 0.1s = 1000 requests/second
       - 1000 clients = 10,000 requests/second
       - Most of these return "no change"

    THE FIX: Push-based architectures (SSE, WebSockets, callbacks)

    Instead of the client asking "anything new?" repeatedly:
    - SSE: Server pushes events over a persistent connection
    - Callbacks: Functions fire when events actually occur
    - Zero wasted requests. Instant notification.

--> Next: Run sse_server.py for push-based events.
--> Next: Run callback_pattern.py for in-process event callbacks.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "polling_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Results saved to {results_path}")

    return results


if __name__ == "__main__":
    demonstrate_polling()
