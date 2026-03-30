"""
Structured logging demo using structlog.
"""

import structlog
import time


def main() -> None:
    log = structlog.get_logger()

    log.info("request_received", user_id="u_123", task="summarize")

    start = time.perf_counter()
    time.sleep(0.2)
    log.info("tool_call", tool="kb_search", latency_ms=round((time.perf_counter() - start) * 1000, 2))

    log.info("decision", route="cheap_model", reason="short_input")
    log.info("request_complete", status="ok")


if __name__ == "__main__":
    main()
