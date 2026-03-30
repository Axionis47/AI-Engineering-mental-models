# Phase 12: Streaming, Async & Real-Time Patterns -- "How Do You Make Agents Feel Alive?"

> **Key Insight**: Latency is a feature. Streaming makes agents feel alive. Async makes them efficient.

## The Story

You have built agents that reason, use tools, coordinate with other agents, and retrieve knowledge. But there is a dirty secret: every one of those agents makes the user stare at a blank screen while it works.

A user sends a message. The agent thinks. Calls a tool. Thinks more. Calls another tool. Generates a response. The user sees... nothing. Silence. For 5, 10, maybe 30 seconds. Then the full response appears all at once.

This is the "dead silence" problem. And it is why users abandon agent-powered applications.

The fix is not faster models. The fix is *architecture*. Streaming delivers tokens the instant they are generated. Async patterns let tools run concurrently instead of sequentially. Event-driven design pushes updates to the client as they happen instead of making the client poll.

This phase transforms your agents from "submit and wait" to "alive and responsive":

```mermaid
graph LR
    subgraph "Blocking Agent"
        A1[User Message] --> B1[Think... silence...]
        B1 --> C1[Tool 1... silence...]
        C1 --> D1[Tool 2... silence...]
        D1 --> E1[Generate... silence...]
        E1 --> F1["Full Response (10s later)"]
    end

    subgraph "Real-Time Agent"
        A2[User Message] --> B2["'Thinking...' (instant)"]
        B2 --> C2["'Searching...' (0.2s)"]
        C2 --> D2["'Analyzing...' (0.5s)"]
        D2 --> E2["Tokens stream live (1s)"]
        E2 --> F2["Done (3s total)"]
    end

    style F1 fill:#ffcdd2
    style F2 fill:#c8e6c9
    style B2 fill:#e1f5fe
    style C2 fill:#e1f5fe
    style D2 fill:#e1f5fe
```

### The Narrative Arc

```
Module 1: "Why does the user see nothing?"            --> Streaming Basics
    |
Module 2: "Why do tools run one at a time?"           --> Async Patterns
    |
Module 3: "Why does the client keep asking 'done yet?'" --> Event-Driven Design
    |
Module 4: "How do we put it all together?"            --> Real-Time Agent
```

---

## What You'll Build

| Module | What You'll Learn | The "Aha!" Moment |
|--------|-------------------|-------------------|
| **01-Streaming Basics** | Why blocking calls create dead silence and how streaming fixes it | "The first token arrived in 0.1s instead of waiting 5s for the full response!" |
| **02-Async Patterns** | How to run independent tools concurrently instead of sequentially | "Three tools that took 6s sequentially now complete in 2s with asyncio.gather!" |
| **03-Event-Driven** | Why polling wastes resources and how SSE and callbacks replace it | "The server pushes events as they happen -- no more 'are we there yet?' loops!" |
| **04-Real-Time Agent** | How to combine streaming, async, and callbacks into a responsive agent | "The user saw activity the entire time -- thinking, tool calls, streaming tokens!" |

---

## Module 1: Streaming Basics

### Why This Matters

A standard (blocking) LLM call works like this: send a prompt, wait for the *entire* response to be generated, receive the full text. If the response takes 5 seconds to generate, the user sees nothing for 5 seconds.

Streaming changes the model: tokens are delivered as they are generated. The first token arrives in milliseconds. The user sees activity immediately.

```mermaid
graph TD
    subgraph "Blocking"
        A1["Send prompt"] --> B1["Wait 5 seconds..."]
        B1 --> C1["Receive full response"]
    end

    subgraph "Streaming"
        A2["Send prompt"] --> B2["Token 1 (0.1s)"]
        B2 --> C2["Token 2 (0.15s)"]
        C2 --> D2["Token 3 (0.2s)"]
        D2 --> E2["... continues ..."]
        E2 --> F2["Done (5s)"]
    end

    style B1 fill:#ffcdd2
    style B2 fill:#c8e6c9
    style C2 fill:#c8e6c9
    style D2 fill:#c8e6c9
```

### The Key Metric: Time-to-First-Token (TTFT)

| Approach | Time-to-First-Token | Time-to-Complete | User Experience |
|----------|---------------------|------------------|-----------------|
| **Blocking** | Same as total time | ~5s | Dead silence, then wall of text |
| **Streaming** | ~0.1s | ~5s | Immediate activity, text flows in |

### Files

- `blocking_response.py` -- Standard blocking call. Times both TTFT and total. Shows the silence problem.
- `streaming_response.py` -- Stream tokens with `stream=True`. Measures TTFT. Shows immediate feedback.
- `streaming_tools.py` -- Streaming with tool use: stream thinking, pause for tools, stream answer.
- `results/latency_comparison.md` -- TTFT and total time comparison.

---

## Module 2: Async Patterns

### Why This Matters

An agent calls three tools: web search (2s), database lookup (1.5s), calculation (0.5s). Sequentially, that is 4 seconds of waiting. But these tools are independent -- they do not depend on each other's results. With async, they run concurrently and total time drops to 2 seconds (the slowest tool).

```mermaid
graph TD
    subgraph "Sequential (4s total)"
        A1["Tool 1: Search (2s)"] --> B1["Tool 2: DB (1.5s)"]
        B1 --> C1["Tool 3: Calc (0.5s)"]
    end

    subgraph "Concurrent (2s total)"
        A2["Tool 1: Search (2s)"] --> D2["All done"]
        B2["Tool 2: DB (1.5s)"] --> D2
        C2["Tool 3: Calc (0.5s)"] --> D2
    end

    style C1 fill:#ffcdd2
    style D2 fill:#c8e6c9
```

### The Speedup Formula

```
Sequential time = sum(tool_times)     = 2.0 + 1.5 + 0.5 = 4.0s
Concurrent time = max(tool_times)     = max(2.0, 1.5, 0.5) = 2.0s
Speedup         = sequential / concurrent = 2x
```

### Files

- `sequential_tools.py` -- Three tools run one after another. Total = sum of durations.
- `concurrent_tools.py` -- Same three tools with `asyncio.gather()`. Total = max of durations.
- `async_agent_loop.py` -- Full async agent loop comparing sync vs async execution.
- `results/concurrency_benchmark.md` -- Timing comparison and speedup analysis.

---

## Module 3: Event-Driven Design

### Why This Matters

How does a client know when the agent has progress to report? Two approaches:

1. **Polling**: Client asks "done yet?" every second. Wasteful -- most polls return nothing.
2. **Push**: Server sends events as they happen. Efficient -- no wasted requests.

```mermaid
graph TD
    subgraph "Polling (wasteful)"
        A1["Client: done?"] --> B1["Server: no"]
        B1 --> C1["Client: done?"]
        C1 --> D1["Server: no"]
        D1 --> E1["Client: done?"]
        E1 --> F1["Server: yes! here's the result"]
    end

    subgraph "SSE Push (efficient)"
        A2["Server: thinking..."] --> B2["Server: calling tool..."]
        B2 --> C2["Server: generating..."]
        C2 --> D2["Server: done! here's the result"]
    end

    style D1 fill:#ffcdd2
    style D2 fill:#c8e6c9
```

### Event Patterns

| Pattern | Mechanism | Pros | Cons |
|---------|-----------|------|------|
| **Polling** | Client loops with GET requests | Simple to implement | Wastes bandwidth, delayed updates |
| **SSE** | Server pushes events over HTTP | Real-time, efficient | One-way (server to client) |
| **Callbacks** | Functions triggered on events | Flexible, decoupled | In-process only |

### Files

- `polling_pattern.py` -- Client polls every second. Shows wasted cycles.
- `sse_server.py` -- SSE server that pushes agent progress events in real time.
- `callback_pattern.py` -- Callback-based event system for agent lifecycle.
- `results/event_architecture.md` -- Architecture comparison and recommendations.

---

## Module 4: Real-Time Agent

### Why This Matters

This module combines everything: streaming tokens, async tool calls, and event-driven progress reporting. The result is an agent where the user sees activity throughout the entire interaction -- no dead silence.

```mermaid
graph LR
    A["User sends message"] --> B["'Thinking...' callback fires"]
    B --> C["Tools run concurrently (async)"]
    C --> D["'Tools complete' callback fires"]
    D --> E["Response streams token by token"]
    E --> F["'Complete' callback fires"]

    style B fill:#e1f5fe
    style C fill:#e1f5fe
    style D fill:#e1f5fe
    style E fill:#c8e6c9
```

### Files

- `naive_agent.py` -- Blocking agent: total silence while working. Times the dead zone.
- `realtime_agent.py` -- Full real-time agent with streaming, async tools, and callbacks.
- `progress_tracking.py` -- Beautiful terminal UI with `rich`: spinners, progress bars, live text.
- `results/realtime_demo.md` -- Before/after comparison of user experience.

---

## Running This Phase

```bash
# Setup
cd phase-12-streaming-async
pip install -r ../requirements.txt

# Make sure Ollama is running
# Ollama running at OLLAMA_HOST (default http://localhost:11434)

# Module 1: Streaming basics (run blocking first, then streaming)
cd 01-streaming-basics
python3 blocking_response.py
python3 streaming_response.py
python3 streaming_tools.py

# Module 2: Async patterns (run sequential first, then concurrent)
cd ../02-async-patterns
python3 sequential_tools.py
python3 concurrent_tools.py
python3 async_agent_loop.py

# Module 3: Event-driven design
cd ../03-event-driven
python3 polling_pattern.py
python3 sse_server.py        # Run in one terminal
# (connect with curl in another: curl http://localhost:8080/events)
python3 callback_pattern.py

# Module 4: Real-time agent (run naive first, then real-time)
cd ../04-realtime-agent
python3 naive_agent.py
python3 realtime_agent.py
python3 progress_tracking.py
```

---

## Key Takeaways

1. **Streaming is about perception, not speed** -- Total generation time is the same. But the user *feels* instant responsiveness because TTFT drops from seconds to milliseconds.
2. **Async is about concurrency, not parallelism** -- Independent tools should not wait for each other. `asyncio.gather()` is the simplest way to run them concurrently.
3. **Push beats poll** -- SSE and callbacks deliver events instantly. Polling wastes bandwidth and adds latency equal to the poll interval.
4. **Combine all three for real-time agents** -- Streaming for token delivery, async for tool concurrency, callbacks for progress reporting. Together they eliminate dead silence.
5. **Architecture matters more than model speed** -- A slow model with good streaming feels faster than a fast model with blocking calls.

---

## Phase 12 Summary

By completing this phase, you can now answer:

| Question | Your Answer |
|----------|-------------|
| What is time-to-first-token and why does it matter? | TTFT is how long before the user sees the first token. Streaming drops it from seconds to milliseconds, eliminating the "dead silence" problem. |
| How does `asyncio.gather()` speed up tool calls? | It runs independent tools concurrently. Total time becomes max(tool_times) instead of sum(tool_times). |
| What is SSE and when do you use it? | Server-Sent Events push data from server to client over HTTP. Use it when the server has progress updates to deliver in real time. |
| Why are callbacks better than polling for agent events? | Callbacks fire instantly when events occur. Polling wastes resources checking for updates and adds latency equal to the poll interval. |
| How do you build a real-time agent? | Combine streaming (token delivery), async (concurrent tools), and callbacks (progress events) so the user sees activity throughout. |

---

## What's Next?

Your agents are now responsive and efficient. But with great capability comes great responsibility. How do you ensure your agent does not generate harmful content, follow malicious instructions, or make dangerous tool calls?

In **Phase 13: Safety & Alignment**, we'll explore:
- Guardrails and content filtering
- Instruction hierarchy and prompt injection defense
- Safe tool execution with sandboxing
- Alignment techniques for production agents

> "A fast, responsive agent that does the wrong thing is worse than a slow one. Safety is not optional."

--> Continue to `../phase-13-safety-alignment/`
