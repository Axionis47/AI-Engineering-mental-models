"""
End-to-end demo of production track concepts.

- Uses real tools
- Injects failures
- Emits structured logs
"""

from __future__ import annotations

from pathlib import Path

from tools.real_tools import file_write, file_read, calculator, json_parse
from failure_injection import FailureConfig, inject
from observability import log, Metrics


def main() -> None:
    metrics = Metrics()
    cfg = FailureConfig(failure_rate=0.15, timeout_rate=0.05, extra_latency_ms=120)

    # Wrap tools with failure injection
    safe_write = inject(file_write, cfg)
    safe_read = inject(file_read, cfg)
    safe_calc = inject(calculator, cfg)
    safe_json = inject(json_parse, cfg)

    # 1) Write a file
    target = Path("/tmp/agentic_demo.txt")
    r1 = safe_write(str(target), "{" + "\"a\":1}")
    log("tool_call", tool=r1.name, ok=r1.ok, latency_ms=r1.latency_ms, error=r1.error)

    # 2) Read it back
    r2 = safe_read(str(target))
    log("tool_call", tool=r2.name, ok=r2.ok, latency_ms=r2.latency_ms, error=r2.error)

    # 3) Parse JSON (intentionally broken if write failed)
    r3 = safe_json(r2.output)
    log("tool_call", tool=r3.name, ok=r3.ok, latency_ms=r3.latency_ms, error=r3.error)

    # 4) Calculator
    r4 = safe_calc("19*7")
    log("tool_call", tool=r4.name, ok=r4.ok, latency_ms=r4.latency_ms, error=r4.error)

    # Summarize
    for r in [r1, r2, r3, r4]:
        if r.ok:
            metrics.success += 1
        else:
            metrics.failure += 1
            metrics.tool_failures += 1

    log("run_summary", **metrics.as_dict())


if __name__ == "__main__":
    main()
