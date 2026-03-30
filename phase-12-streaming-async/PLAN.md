# Phase 12: Streaming, Async & Real-Time Patterns -- Implementation Plan

## Goal

Transform agents from "submit and wait" to "alive and responsive" by teaching three architectural patterns: streaming token delivery, async tool concurrency, and event-driven progress reporting.

## Prerequisites

- Ollama running locally (default: http://localhost:11434)
- Python 3.10+ (for asyncio improvements)
- `rich` library (in requirements.txt)
- Completion of Phases 1-4 (understanding of agents, tools, prompting)

## Architecture

```
phase-12-streaming-async/
    stream_utils.py              # Streaming helpers for Ollama API
    README.md                    # Phase narrative and module guide
    PLAN.md                      # This file
    01-streaming-basics/
        blocking_response.py     # Blocking call -- the "dead silence" problem
        streaming_response.py    # Streaming call -- time-to-first-token
        streaming_tools.py       # Streaming interleaved with tool execution
        results/
            latency_comparison.md
    02-async-patterns/
        sequential_tools.py      # Tools run one after another
        concurrent_tools.py      # Tools run concurrently with asyncio
        async_agent_loop.py      # Full async agent loop
        results/
            concurrency_benchmark.md
    03-event-driven/
        polling_pattern.py       # Client polls for status (wasteful)
        sse_server.py            # Server-Sent Events (push model)
        callback_pattern.py      # Callback-based event system
        results/
            event_architecture.md
    04-realtime-agent/
        naive_agent.py           # Blocking agent -- total silence
        realtime_agent.py        # Streaming + async + callbacks
        progress_tracking.py     # Rich terminal UI for progress
        results/
            realtime_demo.md
    results/
        THE_STORY.md             # Narrative transformation story
```

## Module Breakdown

### Module 1: Streaming Basics (01-streaming-basics/)

**Learning Objective**: Understand why blocking LLM calls create dead silence and how streaming fixes the perceived latency problem.

**Key Concept**: Time-to-First-Token (TTFT) vs Time-to-Complete (TTC). Streaming does not make generation faster -- it makes the *first token* arrive sooner.

**Files**:
1. `blocking_response.py` -- Call Ollama with `stream: false`. Measure TTFT (= TTC). Show the user sees nothing until the full response is ready.
2. `streaming_response.py` -- Call Ollama with `stream: true`. Print each token as it arrives. Measure TTFT (much smaller than TTC).
3. `streaming_tools.py` -- Interleave streaming with simulated tool calls. Stream "thinking", pause for tool, stream "answer".

**Key Metric**: TTFT blocking (~3-5s) vs TTFT streaming (~0.1s).

### Module 2: Async Patterns (02-async-patterns/)

**Learning Objective**: Independent tools should run concurrently, not sequentially. asyncio.gather() is the standard pattern.

**Key Concept**: Sequential time = sum(durations). Concurrent time = max(durations).

**Files**:
1. `sequential_tools.py` -- Three simulated tools with different durations. Run sequentially. Total = sum.
2. `concurrent_tools.py` -- Same three tools with asyncio.gather(). Total = max. Show the speedup.
3. `async_agent_loop.py` -- Full agent loop: async tool dispatch, async LLM call (via asyncio.to_thread), comparison with sync version.

**Key Metric**: 2-3x speedup for independent tool calls.

### Module 3: Event-Driven Design (03-event-driven/)

**Learning Objective**: Push-based architectures (SSE, callbacks) are more efficient and responsive than polling.

**Key Concept**: Polling asks "anything new?" repeatedly. Push says "here's what's new" only when something happens.

**Files**:
1. `polling_pattern.py` -- Simulate polling loop. Count wasted polls. Show the latency gap.
2. `sse_server.py` -- Minimal SSE server using http.server. Streams agent events as they happen.
3. `callback_pattern.py` -- Define callback hooks for agent lifecycle events. Run an agent that fires them.

**Key Metric**: Polling wastes N requests; SSE uses 1 connection; callbacks are instant.

### Module 4: Real-Time Agent (04-realtime-agent/)

**Learning Objective**: Combine streaming, async, and callbacks into a fully responsive agent.

**Key Concept**: The user should see activity at every stage: thinking, tool execution, token generation.

**Files**:
1. `naive_agent.py` -- Blocking agent. Measure total dead silence time.
2. `realtime_agent.py` -- Combines all patterns. User sees activity throughout.
3. `progress_tracking.py` -- Rich library UI: spinners, progress bars, live streaming text.

**Key Metric**: Dead silence time: naive = 100%, real-time = 0%.

## Teaching Strategy

Each module follows the "naive then improved" pattern:
1. Show the problem (blocking, sequential, polling, silent)
2. Measure the problem (timing, wasted cycles)
3. Show the solution (streaming, async, push, real-time)
4. Measure the improvement (TTFT, speedup, efficiency)

This creates visceral understanding -- students *feel* the difference before learning the theory.

## Dependencies

- Python stdlib: `asyncio`, `json`, `urllib.request`, `http.server`, `time`, `threading`
- External: `rich` (for progress_tracking.py only)
- Infrastructure: Ollama running locally

## Success Criteria

After completing this phase, students should be able to:
1. Implement streaming token delivery using Ollama's stream API
2. Use asyncio.gather() to run independent tools concurrently
3. Build a minimal SSE server for real-time event delivery
4. Design callback-based event systems for agent lifecycle
5. Combine all patterns into a responsive, real-time agent
