# Event Architecture: Polling vs SSE vs Callbacks

## The Three Approaches

| Approach | Direction | Connection | Waste | Latency | Complexity |
|----------|-----------|------------|-------|---------|------------|
| **Polling** | Client pulls | Many short | High | Up to interval | Low |
| **SSE** | Server pushes | One persistent | Zero | Instant | Medium |
| **Callbacks** | In-process | N/A | Zero | Instant | Low |

## Polling: The Naive Approach

```
Client                          Server
  |                               |
  |--- GET /status -------------->|  (nothing new)
  |<-- 200 {"status":"running"} --|
  |                               |
  |    ... wait 0.5s ...          |
  |                               |
  |--- GET /status -------------->|  (nothing new)
  |<-- 200 {"status":"running"} --|
  |                               |
  |    ... wait 0.5s ...          |
  |                               |
  |--- GET /status -------------->|  (something changed!)
  |<-- 200 {"status":"complete"} -|
```

**Typical results (3.5s task, 0.1s interval):**
- Total polls: ~35
- Useful polls: ~5
- Wasted polls: ~30 (86% waste)

## SSE: Push-Based Updates

```
Client                          Server
  |                               |
  |--- GET /events (persistent) ->|
  |<-- Content-Type: text/event-stream
  |                               |
  |<-- data: {"status":"start"}  -|  (event happens)
  |                               |
  |    ... server works ...       |
  |                               |
  |<-- data: {"tool":"search"}   -|  (event happens)
  |                               |
  |    ... server works ...       |
  |                               |
  |<-- data: {"status":"done"}   -|  (event happens)
```

**Typical results (same 3.5s task):**
- Total messages: 6 (one per real event)
- Useful messages: 6 (100% useful)
- Wasted messages: 0

## Callbacks: In-Process Events

```python
emitter = AgentEventEmitter()

# Register multiple handlers for same event
emitter.on("tool_start", ui_handler)        # Update UI
emitter.on("tool_start", metrics_handler)   # Collect metrics
emitter.on("tool_start", audit_handler)     # Audit trail

# Agent emits event -> all handlers fire instantly
emitter.emit("tool_start", {"tool": "search"})
```

**Typical results:**
- Handler invocations: Exactly N handlers per event
- Latency: Microseconds (function call, no network)
- Overhead: Negligible

## Efficiency Comparison

```
Polling (0.1s interval, 3.5s task):
  Requests:  ||||||||||||||||||||||||||||||||||||| 35
  Useful:    |||||                                 5
  Wasted:    ||||||||||||||||||||||||||||||||||     30
  Efficiency: 14%

SSE (same task):
  Messages:  ||||||                                6
  Useful:    ||||||                                 6
  Wasted:                                          0
  Efficiency: 100%

Callbacks (same task):
  Calls:     ||||||||||||                          12 (2 handlers x 6 events)
  Useful:    ||||||||||||                          12
  Wasted:                                          0
  Efficiency: 100%
```

## When to Use Each

| Scenario | Best Choice | Why |
|----------|-------------|-----|
| Browser to server | SSE | Persistent HTTP, auto-reconnect |
| Bidirectional communication | WebSockets | Both sides send freely |
| In-process monitoring | Callbacks | No network overhead |
| Legacy systems | Polling | Works everywhere, no special support |
| Multiple clients, same events | SSE | One server, many clients |
| Agent lifecycle hooks | Callbacks | Composable, testable |

## SSE Protocol Quick Reference

```
HTTP/1.1 200 OK
Content-Type: text/event-stream
Cache-Control: no-cache
Connection: keep-alive

: this is a comment (keepalive)

retry: 3000

id: 1
event: task_update
data: {"status": "running", "progress": 0.2}

id: 2
event: tool_result
data: {"tool": "search", "result": "found 5 articles"}

id: 3
event: task_complete
data: {"status": "complete", "result": "analysis done"}
```

## Callback Event System Quick Reference

```python
class AgentEventEmitter:
    def __init__(self):
        self._handlers = {}

    def on(self, event, handler):
        self._handlers.setdefault(event, []).append(handler)

    def emit(self, event, data):
        for handler in self._handlers.get(event, []):
            handler(data)
        for handler in self._handlers.get("*", []):
            handler(data)
```

## Agent Lifecycle Events

| Event | When | Data |
|-------|------|------|
| `plan_start` | Agent begins planning | query |
| `plan_complete` | Planning done | plan text |
| `tool_start` | Tool call begins | tool_name, args |
| `tool_complete` | Tool call done | tool_name, result, duration |
| `token` | Each generated token | token text |
| `answer_start` | Answer generation begins | - |
| `answer_complete` | Answer done | token_count |
| `error` | Error occurred | error message |
| `complete` | Everything done | total_duration |

## Files

- `polling_pattern.py` -- Demonstrates polling waste at different intervals
- `sse_server.py` -- Simulates SSE server/client with protocol explanation
- `callback_pattern.py` -- Event emitter with multiple handler types
