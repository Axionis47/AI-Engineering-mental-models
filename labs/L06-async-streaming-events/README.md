# L06: Async, Streaming, and Event Patterns

## Objective

Demonstrate measurable latency gains from concurrency and map runtime responsiveness patterns.

## Timebox (90 minutes)

1. 10 min: responsiveness framing
2. 55 min: sequential vs concurrent + event demos
3. 15 min: benchmark artifact
4. 10 min: checkoff

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L06
```

Manual command sequence:

```bash
python3 interview-prep/run_module.py phase-12-streaming-async/02-async-patterns/sequential_tools.py
python3 interview-prep/run_module.py phase-12-streaming-async/02-async-patterns/concurrent_tools.py
python3 interview-prep/run_module.py phase-12-streaming-async/03-event-driven/callback_pattern.py
python3 interview-prep/run_module.py phase-12-streaming-async/04-realtime-agent/realtime_agent.py
```

## Required Artifacts

- `labs/results/L06/async_latency_benchmark.md`
- `labs/results/L06/checkoff.json`

## Pass Gate

- Shows measured wall-clock speedup from concurrent execution.
- Explains one event-driven observability benefit.
