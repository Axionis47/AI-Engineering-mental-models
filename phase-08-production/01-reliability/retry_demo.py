"""
Retry demo with exponential backoff.
"""

import random
import time
from tenacity import retry, stop_after_attempt, wait_exponential


class TransientError(Exception):
    pass


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=0.2, min=0.2, max=1.5))
def flaky_call() -> str:
    if random.random() < 0.7:
        raise TransientError("transient failure")
    return "ok"


def main() -> None:
    start = time.time()
    try:
        result = flaky_call()
        print("result:", result)
    except Exception as e:
        print("failed after retries:", e)
    finally:
        print("elapsed_s:", round(time.time() - start, 2))


if __name__ == "__main__":
    main()
