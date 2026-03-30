"""
Minimal circuit breaker simulation.
"""

import time


class CircuitBreaker:
    def __init__(self, failure_threshold: int = 3, reset_timeout_s: float = 2.0) -> None:
        self.failure_threshold = failure_threshold
        self.reset_timeout_s = reset_timeout_s
        self.failures = 0
        self.state = "CLOSED"
        self.opened_at = 0.0

    def call(self, fn, *args, **kwargs):
        if self.state == "OPEN":
            if time.time() - self.opened_at > self.reset_timeout_s:
                self.state = "HALF_OPEN"
            else:
                raise RuntimeError("circuit_open")

        try:
            result = fn(*args, **kwargs)
            self.failures = 0
            self.state = "CLOSED"
            return result
        except Exception:
            self.failures += 1
            if self.failures >= self.failure_threshold:
                self.state = "OPEN"
                self.opened_at = time.time()
            raise


def always_fail() -> str:
    raise RuntimeError("upstream_error")


def main() -> None:
    cb = CircuitBreaker()
    for i in range(6):
        try:
            cb.call(always_fail)
        except Exception as e:
            print(f"attempt {i+1} -> {e} (state={cb.state})")
            time.sleep(0.3)

    time.sleep(2.1)
    try:
        cb.call(always_fail)
    except Exception as e:
        print(f"after reset -> {e} (state={cb.state})")


if __name__ == "__main__":
    main()
