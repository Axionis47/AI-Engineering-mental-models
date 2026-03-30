# Production Track

> Real tools, failure injection, observability, and CI gating.

This track is the bridge between learning patterns and shipping agents.

---

## What You Get

- **Real tools** with timeouts and error handling
- **Failure injection** to test resilience
- **Structured logging** for observability
- **CI gating** to block regressions

---

## Quick Start

```bash
cd /Users/sid47/AI_Engineering/agentic-ai-fundamentals/production-track
python3 demo.py
```

This runs a small agent loop with tool calls, injected failures, and structured logs.

---

## Files

- `tools/real_tools.py` — safe tool wrappers
- `failure_injection.py` — chaos testing
- `observability.py` — JSON logs + metrics
- `ci_gate.py` — threshold gate for eval summaries
- `demo.py` — end-to-end example

---

## CI Gate (Example)

```bash
python3 ci_gate.py --summary /path/to/summary.json --min-success 0.8 --max-cost 0.01
```

Exit code `0` means pass, non‑zero means block release.
