"""
Progress Tracking: Real-Time Agent Status Display

WHY THIS EXISTS:
When an agent runs multiple steps -- planning, tool calls, synthesis --
the user should see exactly where the agent is in the pipeline. This
module shows how to build a simple but effective progress display using
only print statements (no external libraries like rich required).

THE PROBLEM:
Even with streaming tokens, the user does not know the overall progress.
They see tokens appearing but have no idea: How many tools are left?
What percentage is complete? How long will it take?

THE SOLUTION:
A step-based progress tracker that:
  1. Defines the pipeline steps upfront
  2. Updates the display as each step starts and completes
  3. Shows elapsed time, step status, and overall progress
  4. Uses simple print statements (works in any terminal)

RUN THIS:
    python progress_tracking.py

OBSERVE:
- Each step shows its status: pending, running, or complete
- A progress bar shows overall completion percentage
- Elapsed time updates as the agent progresses
- The display is simple but informative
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
# Progress Tracker
# ---------------------------------------------------------------------------

class ProgressTracker:
    """
    Tracks and displays progress through a multi-step agent pipeline.

    Each step has a name, weight (for progress calculation), and status.
    The display updates in-place using simple print statements.
    """

    STATUS_PENDING = "pending"
    STATUS_RUNNING = "running"
    STATUS_COMPLETE = "complete"
    STATUS_ERROR = "error"

    def __init__(self, steps: list):
        """
        Initialize with a list of step definitions.

        Args:
            steps: List of dicts with "name" and "weight" keys.
                   Weight determines how much of the progress bar
                   this step occupies (proportional).
        """
        self.steps = []
        for s in steps:
            self.steps.append({
                "name": s["name"],
                "weight": s.get("weight", 1.0),
                "status": self.STATUS_PENDING,
                "start_time": None,
                "end_time": None,
                "duration": None,
                "details": "",
            })

        total_weight = sum(s["weight"] for s in self.steps)
        for s in self.steps:
            s["pct"] = s["weight"] / total_weight

        self.start_time = time.perf_counter()
        self.current_step = -1

    def start_step(self, index: int, details: str = ""):
        """Mark a step as running."""
        self.current_step = index
        step = self.steps[index]
        step["status"] = self.STATUS_RUNNING
        step["start_time"] = time.perf_counter()
        step["details"] = details
        self._display()

    def complete_step(self, index: int, details: str = ""):
        """Mark a step as complete."""
        step = self.steps[index]
        step["status"] = self.STATUS_COMPLETE
        step["end_time"] = time.perf_counter()
        step["duration"] = round(step["end_time"] - step["start_time"], 3)
        if details:
            step["details"] = details
        self._display()

    def error_step(self, index: int, error: str):
        """Mark a step as failed."""
        step = self.steps[index]
        step["status"] = self.STATUS_ERROR
        step["end_time"] = time.perf_counter()
        step["duration"] = round(step["end_time"] - step["start_time"], 3)
        step["details"] = f"ERROR: {error}"
        self._display()

    def get_progress(self) -> float:
        """Calculate overall progress (0.0 to 1.0)."""
        progress = 0.0
        for step in self.steps:
            if step["status"] == self.STATUS_COMPLETE:
                progress += step["pct"]
            elif step["status"] == self.STATUS_RUNNING:
                # Running steps count as half complete for progress display
                progress += step["pct"] * 0.5
        return min(progress, 1.0)

    def _status_marker(self, status: str) -> str:
        """Return a text marker for a status."""
        markers = {
            self.STATUS_PENDING: "[ ]",
            self.STATUS_RUNNING: "[>]",
            self.STATUS_COMPLETE: "[x]",
            self.STATUS_ERROR: "[!]",
        }
        return markers.get(status, "[ ]")

    def _display(self):
        """Print the current progress state."""
        elapsed = time.perf_counter() - self.start_time
        progress = self.get_progress()
        bar_width = 30
        filled = int(progress * bar_width)
        bar = "#" * filled + "." * (bar_width - filled)

        print(f"\n  [{elapsed:>5.1f}s] Progress: [{bar}] {progress:>5.1%}")
        print(f"  {'':8s} {'Step':<25s} {'Status':<12s} {'Time':<10s} Details")
        print(f"  {'':8s} {'-'*25} {'-'*12} {'-'*10} {'-'*20}")

        for i, step in enumerate(self.steps):
            marker = self._status_marker(step["status"])
            dur = f"{step['duration']:.2f}s" if step["duration"] else ""
            details = step["details"][:40]
            name = step["name"]

            print(f"  {'':8s} {marker} {name:<22s} {step['status']:<12s} {dur:<10s} {details}")

        print()

    def get_summary(self) -> dict:
        """Return a summary of all steps."""
        total_time = time.perf_counter() - self.start_time
        return {
            "total_time": round(total_time, 3),
            "steps": [
                {
                    "name": s["name"],
                    "status": s["status"],
                    "duration": s["duration"],
                    "details": s["details"],
                }
                for s in self.steps
            ],
        }


# ---------------------------------------------------------------------------
# Agent with progress tracking
# ---------------------------------------------------------------------------

def run_agent_with_progress(query: str) -> dict:
    """
    Run an agent pipeline with step-by-step progress tracking.

    Each step updates the progress display as it starts and completes.
    """
    print("=" * 60)
    print("PROGRESS TRACKING: Real-Time Agent Status")
    print("=" * 60)
    print(f"\n  Query: {query}")

    # Define the pipeline steps
    tracker = ProgressTracker([
        {"name": "Planning", "weight": 1.5},
        {"name": "Tool: web_search", "weight": 2.0},
        {"name": "Tool: database_lookup", "weight": 1.5},
        {"name": "Tool: calculator", "weight": 0.5},
        {"name": "Synthesizing answer", "weight": 2.0},
    ])

    # Step 0: Planning
    tracker.start_step(0, "Calling LLM to plan tool usage")
    plan_result = blocking_generate(
        prompt=f"What tools should I use for: {query}? Be brief.",
        max_tokens=50,
    )
    tracker.complete_step(0, f"Plan: {plan_result['response'][:40]}...")

    # Step 1: Web search
    tracker.start_step(1, "Searching for async patterns")
    time.sleep(2.0)  # Simulated
    tracker.complete_step(1, "Found 5 relevant articles")

    # Step 2: Database lookup
    tracker.start_step(2, "Querying performance_metrics table")
    time.sleep(1.5)  # Simulated
    tracker.complete_step(2, "147 records, avg=230ms")

    # Step 3: Calculator
    tracker.start_step(3, "Computing improvement factor")
    time.sleep(0.5)  # Simulated
    tracker.complete_step(3, "Result: 2.3x improvement")

    # Step 4: Synthesis
    tracker.start_step(4, "Generating final answer")
    answer_result = blocking_generate(
        prompt=(
            f"User asked: {query}\n"
            "Search found 5 articles on async patterns.\n"
            "Database shows avg=230ms response time.\n"
            "Calculator shows 2.3x improvement.\n"
            "Give a comprehensive answer in 3 sentences."
        ),
        max_tokens=100,
    )
    tracker.complete_step(4, f"Answer: {answer_result['response'][:40]}...")

    # --- Final display ---
    summary = tracker.get_summary()

    print("=" * 60)
    print("FINAL ANSWER")
    print("=" * 60)
    print(f"\n  {answer_result['response'][:400]}")

    print(f"\n{'='*60}")
    print("PROGRESS TRACKING ANALYSIS")
    print("=" * 60)

    print(f"""
    Total time: {summary['total_time']:.2f}s

    Step breakdown:""")

    for step in summary["steps"]:
        dur = step["duration"] or 0
        bar = "#" * int(dur / max(summary["total_time"], 0.001) * 25)
        print(f"      {step['name']:<25s} {dur:>5.2f}s |{bar}|")

    print("""
    HOW PROGRESS TRACKING WORKS:

    1. DEFINE STEPS: List all pipeline steps with weights
       - Weights determine progress bar proportions
       - A 2.0 weight step fills 2x the bar of a 1.0 weight step

    2. UPDATE ON TRANSITIONS: Call start/complete for each step
       - start_step(i): Marks step as running
       - complete_step(i): Marks step as done, records duration

    3. DISPLAY: Progress bar + step table updates each transition
       - [ ] = pending (not started)
       - [>] = running (currently executing)
       - [x] = complete (finished successfully)
       - [!] = error (something went wrong)

    WHY THIS MATTERS:

    Without progress tracking:
      "Is it still running? How long will it take? What is it doing?"

    With progress tracking:
      "Step 3 of 5 complete, 2 more tools to go, ~3 seconds left."

    The user has CONTEXT. They know what has happened, what is
    happening now, and roughly how much is left. This transforms
    the experience from anxious waiting to informed observation.

--> This completes Phase 12: Streaming, Async, and Real-Time Patterns.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "progress_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Results saved to {results_path}")

    return summary


if __name__ == "__main__":
    run_agent_with_progress("What async patterns improve agent response times?")
