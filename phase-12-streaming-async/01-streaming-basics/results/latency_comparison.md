# Latency Comparison: Blocking vs Streaming

## Key Metric: Time-to-First-Token (TTFT)

| Approach | TTFT | Total Time | Dead Silence |
|----------|------|------------|--------------|
| **Blocking** | ~3-5s (= total) | ~3-5s | 100% of total |
| **Streaming** | ~0.05-0.2s | ~3-5s | <5% of total |

## What the Numbers Mean

**Blocking**: TTFT equals total generation time. If the model takes 5 seconds to
generate 150 tokens, the user sees nothing for 5 seconds, then the entire
response appears at once.

**Streaming**: TTFT is the time for the *first token* to arrive. The model starts
sending tokens almost immediately (~50-200ms). Total time is the same, but the
user sees activity from the start.

## The Perception Gap

Total generation time is the same for both approaches. The model processes tokens
at the same rate. But the *perceived* experience is radically different:

```
Blocking:
t=0                                                    t=5s
|..................... silence .........................|ALL TEXT|

Streaming:
t=0   t=0.1s                                           t=5s
|.....|T|o|k|e|n|s| |a|p|p|e|a|r| |o|n|e| |b|y| |...|done|
```

## With Tool Calls

When an agent uses tools, the gap widens further:

| Phase | Blocking | Streaming |
|-------|----------|-----------|
| Thinking | Silence | Tokens stream |
| Tool 1 | Silence | "Calling search..." with progress |
| Tool 2 | Silence | "Calculating..." with progress |
| Answer | Silence | Tokens stream |
| **User sees** | Nothing for 8-10s | Activity throughout |

## Implementation Notes

- Ollama's `/api/generate` with `"stream": true` returns one JSON object per line
- Each object contains `"response"` (token text) and `"done"` (boolean)
- Print with `end=""` and `flush=True` for immediate display
- Use `time.perf_counter()` for accurate timing (not `time.time()`)

## Files

- `blocking_response.py` -- Demonstrates the dead silence problem with measurements
- `streaming_response.py` -- Shows streaming with TTFT measurement and comparison
- `streaming_tools.py` -- Interleaves streaming with tool execution for full agent UX
