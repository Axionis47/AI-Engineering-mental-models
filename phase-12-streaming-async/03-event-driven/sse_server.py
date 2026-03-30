"""
Server-Sent Events (SSE): Efficient Push-Based Updates

WHY THIS EXISTS:
Polling wastes resources by asking "anything new?" repeatedly. SSE flips
the model: the server pushes updates to the client over a single persistent
HTTP connection. The client opens one connection and receives events as
they happen -- zero wasted requests, instant notification.

THE PROBLEM:
With polling, the client makes N requests and most return "no change."
With SSE, the server sends exactly M events (one per actual update).
If only 5 things happen during a task, SSE sends 5 messages. Polling
at 0.1s intervals would make 35+ requests for the same information.

THE SOLUTION:
SSE uses standard HTTP with Content-Type: text/event-stream. The server
keeps the connection open and writes events in a specific format:
    data: {"status": "running", "progress": 0.5}\n\n

This demo simulates an SSE server using Python stdlib (no Flask required).
It demonstrates the protocol format and shows how events flow from
server to client over a single connection.

RUN THIS:
    python sse_server.py

OBSERVE:
- Events arrive exactly when they happen (no polling delay)
- Only real updates are sent (no wasted messages)
- The SSE protocol format is simple plain text
- One persistent connection replaces hundreds of poll requests
"""

from pathlib import Path
import sys
import json
import time
import threading
import io

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

PHASE_ROOT = Path(__file__).resolve().parents[1]
if str(PHASE_ROOT) not in sys.path:
    sys.path.append(str(PHASE_ROOT))

from stream_utils import stream_generate, stream_generate_timed, blocking_generate


# ---------------------------------------------------------------------------
# SSE Protocol Formatter
# ---------------------------------------------------------------------------

class SSEFormatter:
    """
    Formats events according to the SSE (Server-Sent Events) protocol.

    The SSE protocol is simple text over HTTP:
        - Each event starts with "data: " followed by the payload
        - Events are separated by two newlines (\n\n)
        - Optional "event:" field for named events
        - Optional "id:" field for resumption
        - Optional "retry:" field for reconnection interval

    Reference: https://html.spec.whatwg.org/multipage/server-sent-events.html
    """

    @staticmethod
    def format_event(data: dict, event_type: str = None, event_id: str = None) -> str:
        """
        Format a single SSE event as a string.

        Args:
            data: The event payload (will be JSON-serialized)
            event_type: Optional event type (maps to EventSource event listeners)
            event_id: Optional event ID (for Last-Event-ID reconnection)

        Returns:
            Formatted SSE event string
        """
        lines = []
        if event_id is not None:
            lines.append(f"id: {event_id}")
        if event_type is not None:
            lines.append(f"event: {event_type}")
        lines.append(f"data: {json.dumps(data)}")
        lines.append("")  # Empty line terminates the event
        lines.append("")  # Second newline for the \n\n separator
        return "\n".join(lines)

    @staticmethod
    def format_comment(text: str) -> str:
        """Format an SSE comment (lines starting with colon)."""
        return f": {text}\n\n"

    @staticmethod
    def format_retry(milliseconds: int) -> str:
        """Format a retry directive."""
        return f"retry: {milliseconds}\n\n"


# ---------------------------------------------------------------------------
# Simulated SSE Server (no actual HTTP -- demonstrates the protocol)
# ---------------------------------------------------------------------------

class SimulatedSSEServer:
    """
    Simulates an SSE server that streams agent task events.

    Instead of starting a real HTTP server, this class generates
    the exact byte stream that a real SSE server would send. This
    lets us demonstrate the protocol without requiring Flask or
    any web framework.

    In production, this would be an HTTP endpoint like:
        GET /api/agent/task/123/events
        Content-Type: text/event-stream
        Cache-Control: no-cache
        Connection: keep-alive
    """

    def __init__(self):
        self.formatter = SSEFormatter()
        self.events = []

    def generate_task_events(self, query: str):
        """
        Generator that yields SSE-formatted events for an agent task.

        This simulates what a real SSE endpoint would stream to clients.
        Each yield is one SSE event, formatted according to the protocol.
        """
        task_start = time.perf_counter()

        # HTTP headers (in a real server, these come from the framework)
        yield "HTTP/1.1 200 OK\n"
        yield "Content-Type: text/event-stream\n"
        yield "Cache-Control: no-cache\n"
        yield "Connection: keep-alive\n"
        yield "\n"

        # Retry directive: tell client to reconnect after 3 seconds if disconnected
        yield self.formatter.format_retry(3000)

        # Comment: keepalive / metadata
        yield self.formatter.format_comment("SSE stream for agent task")

        # Event 1: Task started
        event = {
            "status": "running",
            "phase": "planning",
            "progress": 0.0,
            "message": f"Starting analysis of \'{query}\'",
            "timestamp": round(time.perf_counter() - task_start, 3),
        }
        self.events.append(event)
        yield self.formatter.format_event(event, event_type="task_update", event_id="1")
        time.sleep(0.8)

        # Event 2: Planning complete
        event = {
            "status": "running",
            "phase": "tool_execution",
            "progress": 0.2,
            "message": "Planning complete. Calling web_search and database_lookup.",
            "timestamp": round(time.perf_counter() - task_start, 3),
        }
        self.events.append(event)
        yield self.formatter.format_event(event, event_type="task_update", event_id="2")
        time.sleep(1.0)

        # Event 3: First tool done
        event = {
            "status": "running",
            "phase": "tool_execution",
            "progress": 0.5,
            "message": "web_search complete: found 5 relevant articles.",
            "timestamp": round(time.perf_counter() - task_start, 3),
        }
        self.events.append(event)
        yield self.formatter.format_event(event, event_type="tool_result", event_id="3")
        time.sleep(0.7)

        # Event 4: Second tool done
        event = {
            "status": "running",
            "phase": "tool_execution",
            "progress": 0.7,
            "message": "database_lookup complete: 147 records analyzed.",
            "timestamp": round(time.perf_counter() - task_start, 3),
        }
        self.events.append(event)
        yield self.formatter.format_event(event, event_type="tool_result", event_id="4")
        time.sleep(0.5)

        # Event 5: Synthesis started
        event = {
            "status": "running",
            "phase": "synthesis",
            "progress": 0.85,
            "message": "Generating final answer from tool results.",
            "timestamp": round(time.perf_counter() - task_start, 3),
        }
        self.events.append(event)
        yield self.formatter.format_event(event, event_type="task_update", event_id="5")
        time.sleep(0.5)

        # Event 6: Task complete
        event = {
            "status": "complete",
            "phase": "done",
            "progress": 1.0,
            "message": "Analysis complete. Found 3 key async patterns.",
            "result": f"Analysis of \'{query}\' identified SSE, WebSockets, and callbacks.",
            "timestamp": round(time.perf_counter() - task_start, 3),
        }
        self.events.append(event)
        yield self.formatter.format_event(event, event_type="task_complete", event_id="6")


# ---------------------------------------------------------------------------
# Simulated SSE Client
# ---------------------------------------------------------------------------

def sse_client_receive(server: SimulatedSSEServer, query: str) -> dict:
    """
    Simulate an SSE client receiving events from the server.

    In a real browser, this would be:
        const source = new EventSource('/api/agent/task/123/events');
        source.addEventListener('task_update', (e) => {
            const data = JSON.parse(e.data);
            updateUI(data);
        });
    """
    print("  SSE Client: Opening connection...\n")

    events_received = 0
    start = time.perf_counter()
    received_events = []

    for raw_event in server.generate_task_events(query):
        elapsed = time.perf_counter() - start

        # Parse the raw SSE text
        if raw_event.startswith("HTTP/") or raw_event.startswith("Content-Type"):
            print(f"    [{elapsed:>5.2f}s] HEADER: {raw_event.strip()}")
            continue
        if raw_event.startswith(": "):
            print(f"    [{elapsed:>5.2f}s] COMMENT: {raw_event.strip()}")
            continue
        if raw_event.startswith("retry:"):
            print(f"    [{elapsed:>5.2f}s] RETRY: {raw_event.strip()}")
            continue
        if raw_event.strip() == "":
            continue

        # This is an actual event
        events_received += 1

        # Parse the SSE fields
        lines = raw_event.strip().split("\n")
        event_type = None
        event_id = None
        data_str = None

        for line in lines:
            if line.startswith("event: "):
                event_type = line[7:]
            elif line.startswith("id: "):
                event_id = line[4:]
            elif line.startswith("data: "):
                data_str = line[6:]

        if data_str:
            data = json.loads(data_str)
            received_events.append({
                "event_num": events_received,
                "time": round(elapsed, 3),
                "type": event_type,
                "id": event_id,
                "data": data,
            })

            # Display the event
            progress_bar = "#" * int(data.get("progress", 0) * 30)
            progress_empty = "." * (30 - len(progress_bar))
            print(
                f"    [{elapsed:>5.2f}s] EVENT #{events_received} "
                f"(type={event_type}, id={event_id})"
            )
            print(
                f"             [{progress_bar}{progress_empty}] "
                f"{data.get('progress', 0):.0%}"
            )
            print(f"             {data.get('message', '')}")
            print()

    total_time = time.perf_counter() - start

    return {
        "total_events": events_received,
        "total_time": round(total_time, 3),
        "events": received_events,
    }


# ---------------------------------------------------------------------------
# SSE Protocol Explanation
# ---------------------------------------------------------------------------

def show_sse_protocol():
    """Display the raw SSE protocol format."""
    print("\n" + "=" * 60)
    print("SSE PROTOCOL FORMAT")
    print("=" * 60)

    formatter = SSEFormatter()

    print("\n  A raw SSE event looks like this on the wire:\n")

    example = formatter.format_event(
        data={"status": "running", "progress": 0.5, "message": "Tool complete"},
        event_type="task_update",
        event_id="3",
    )

    for line in example.split("\n"):
        if line:
            print(f"    {line}")
        else:
            print(f"    (empty line -- event separator)")

    print("""
  KEY RULES:
    1. Each field is on its own line: "field: value"
    2. Events end with two newlines (\\n\\n)
    3. "data:" is the payload (usually JSON)
    4. "event:" is the event type (for addEventListener)
    5. "id:" enables resumption (Last-Event-ID header)
    6. "retry:" sets reconnection interval in milliseconds
    7. Lines starting with ":" are comments (ignored by client)

  HTTP HEADERS:
    Content-Type: text/event-stream
    Cache-Control: no-cache
    Connection: keep-alive

  BROWSER CLIENT:
    const source = new EventSource('/api/events');
    source.addEventListener('task_update', (event) => {
        const data = JSON.parse(event.data);
        console.log(data.message);
    });
""")


# ---------------------------------------------------------------------------
# Main demonstration
# ---------------------------------------------------------------------------

def demonstrate_sse():
    """Full SSE demonstration: protocol + simulated server/client."""
    print("=" * 60)
    print("SERVER-SENT EVENTS (SSE): Push-Based Updates")
    print("=" * 60)

    # Part 1: Show the protocol
    show_sse_protocol()

    # Part 2: Simulate server/client interaction
    print("=" * 60)
    print("SIMULATED SSE SERVER/CLIENT")
    print("=" * 60)
    print()

    server = SimulatedSSEServer()
    result = sse_client_receive(server, "async programming patterns")

    # Part 3: Comparison with polling
    print("=" * 60)
    print("SSE vs POLLING COMPARISON")
    print("=" * 60)

    print(f"""
    Metric               Polling (0.1s)    SSE
    -----------------------------------------------
    Total requests:      ~35               1 (persistent)
    Messages received:   ~35               {result['total_events']}
    Useful messages:     ~5                {result['total_events']}
    Wasted messages:     ~30               0
    Max detection lag:   0.1s              0.0s (instant)
    Connection overhead: 35 TCP handshakes 1 TCP connection

    WHY SSE WINS:

    1. ZERO WASTE: Only sends when something actually happens
    2. INSTANT: Client receives events the moment they occur
    3. EFFICIENT: One persistent connection, no repeated headers
    4. SIMPLE: Standard HTTP, works through proxies and firewalls
    5. AUTO-RECONNECT: Built-in reconnection with Last-Event-ID

    SSE vs WEBSOCKETS:
    - SSE is one-directional (server to client)
    - WebSockets are bidirectional
    - SSE is simpler (just HTTP) and sufficient for agent progress
    - Use WebSockets only if the client needs to send frequent messages

--> Next: Run callback_pattern.py for in-process event callbacks.
""")

    # Save results
    results_path = Path(__file__).parent / "results" / "sse_results.json"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as f:
        json.dump({
            "total_events": result["total_events"],
            "total_time": result["total_time"],
            "events": result["events"],
            "protocol": "text/event-stream",
            "comparison": {
                "polling_requests": "~35 (at 0.1s interval)",
                "sse_connections": 1,
                "wasted_polling": "~30",
                "wasted_sse": 0,
            },
        }, f, indent=2)
    print(f"Results saved to {results_path}")

    return result


if __name__ == "__main__":
    demonstrate_sse()
