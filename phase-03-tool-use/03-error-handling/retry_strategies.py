"""
Retry Strategies: Exponential Backoff and Smart Retries

WHY THIS EXISTS:
This demonstrates production-grade retry patterns:
- Exponential backoff for rate limits
- Jitter to prevent thundering herd
- Max retries to avoid infinite loops
- Different strategies for different errors

THE PATTERNS:
1. Exponential backoff: 1s → 2s → 4s → 8s
2. Jitter: Random variation to spread load
3. Error classification: Retry vs don't retry
4. Circuit breaker: Stop trying when it's hopeless

RUN THIS:
    python3 retry_strategies.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Retries with increasing delays
- Smart decisions about when to retry
- Eventually succeeds or gracefully fails
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
from dotenv import load_dotenv
import json
import random
import time
from typing import Optional, Callable, Any
from dataclasses import dataclass
from enum import Enum

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# ============================================================
# ERROR CLASSIFICATION
# ============================================================

class ErrorType(Enum):
    """Classification of errors for retry decisions."""
    TRANSIENT = "transient"      # Network glitch, retry likely to help
    RATE_LIMIT = "rate_limit"    # Too many requests, wait and retry
    SERVER_ERROR = "server"      # 5xx errors, might recover
    CLIENT_ERROR = "client"      # 4xx errors, don't retry (our fault)
    TIMEOUT = "timeout"          # Took too long, might work on retry
    UNKNOWN = "unknown"          # Unknown error type


def classify_error(error: Exception) -> ErrorType:
    """Classify an error to determine retry strategy."""
    error_str = str(error).lower()

    if "rate limit" in error_str or "429" in error_str:
        return ErrorType.RATE_LIMIT
    elif "timeout" in error_str or "timed out" in error_str:
        return ErrorType.TIMEOUT
    elif "500" in error_str or "502" in error_str or "503" in error_str:
        return ErrorType.SERVER_ERROR
    elif "400" in error_str or "401" in error_str or "403" in error_str or "404" in error_str:
        return ErrorType.CLIENT_ERROR
    elif "connection" in error_str or "network" in error_str:
        return ErrorType.TRANSIENT
    else:
        return ErrorType.UNKNOWN


def should_retry(error_type: ErrorType) -> bool:
    """Determine if we should retry based on error type."""
    # Don't retry client errors (4xx) - they won't magically fix themselves
    if error_type == ErrorType.CLIENT_ERROR:
        return False

    # Retry everything else
    return True


# ============================================================
# RETRY STRATEGIES
# ============================================================

@dataclass
class RetryConfig:
    """Configuration for retry behavior."""
    max_retries: int = 3
    initial_delay: float = 1.0  # seconds
    max_delay: float = 30.0     # seconds
    exponential_base: float = 2.0
    jitter: bool = True         # Add randomness to prevent thundering herd


def calculate_delay(attempt: int, config: RetryConfig, error_type: ErrorType) -> float:
    """Calculate delay before next retry attempt."""

    # Base exponential backoff
    delay = config.initial_delay * (config.exponential_base ** attempt)

    # Rate limits get extra delay
    if error_type == ErrorType.RATE_LIMIT:
        delay *= 2  # Double the wait for rate limits

    # Cap at max delay
    delay = min(delay, config.max_delay)

    # Add jitter (random 0-50% of delay)
    if config.jitter:
        jitter_amount = delay * random.uniform(0, 0.5)
        delay += jitter_amount

    return delay


def retry_with_backoff(
    func: Callable[[], Any],
    config: RetryConfig = RetryConfig(),
    operation_name: str = "operation"
) -> tuple[bool, Any, list]:
    """
    Execute a function with exponential backoff retry.

    Returns: (success, result_or_error, attempt_log)
    """
    attempts = []

    for attempt in range(config.max_retries + 1):
        try:
            start_time = time.time()
            result = func()
            elapsed = time.time() - start_time

            attempts.append({
                "attempt": attempt + 1,
                "status": "success",
                "elapsed": f"{elapsed:.2f}s"
            })

            return True, result, attempts

        except Exception as e:
            error_type = classify_error(e)
            elapsed = time.time() - start_time if 'start_time' in dir() else 0

            attempt_info = {
                "attempt": attempt + 1,
                "status": "failed",
                "error": str(e),
                "error_type": error_type.value,
                "elapsed": f"{elapsed:.2f}s"
            }

            # Check if we should retry
            if not should_retry(error_type):
                attempt_info["action"] = "no_retry (client error)"
                attempts.append(attempt_info)
                return False, e, attempts

            # Check if we have retries left
            if attempt >= config.max_retries:
                attempt_info["action"] = "max_retries_reached"
                attempts.append(attempt_info)
                return False, e, attempts

            # Calculate delay and wait
            delay = calculate_delay(attempt, config, error_type)
            attempt_info["action"] = f"retry_after_{delay:.2f}s"
            attempts.append(attempt_info)

            print(f"  [{operation_name}] Attempt {attempt + 1} failed: {e}")
            print(f"  [{operation_name}] Waiting {delay:.2f}s before retry...")
            time.sleep(delay)

    return False, Exception("Unknown error"), attempts


# ============================================================
# SIMULATED UNRELIABLE SERVICE
# ============================================================

class UnreliableService:
    """Simulates a service that gradually becomes more reliable with retries."""

    def __init__(self, initial_failure_rate: float = 0.8):
        self.failure_rate = initial_failure_rate
        self.call_count = 0

    def call(self, operation: str) -> dict:
        """Make a call that might fail."""
        self.call_count += 1

        # Failure rate decreases with each call (simulating transient issues resolving)
        effective_failure_rate = self.failure_rate * (0.7 ** (self.call_count - 1))

        if random.random() < effective_failure_rate:
            # Generate random error
            errors = [
                Exception("Connection timeout after 30 seconds"),
                Exception("429 Rate limit exceeded"),
                Exception("503 Service Unavailable"),
                Exception("Network connection reset"),
            ]
            raise random.choice(errors)

        return {
            "operation": operation,
            "status": "success",
            "data": f"Result for {operation}",
            "call_number": self.call_count
        }


# ============================================================
# TOOLS WITH RETRY LOGIC
# ============================================================

TOOLS = [
    {
        "name": "reliable_fetch",
        "description": "Fetches data with automatic retry on failure. Uses exponential backoff.",
        "input_schema": {
            "type": "object",
            "properties": {
                "resource": {
                    "type": "string",
                    "description": "The resource to fetch"
                }
            },
            "required": ["resource"]
        }
    }
]


def execute_with_retry(tool_name: str, tool_input: dict) -> str:
    """Execute tool with retry logic."""

    if tool_name == "reliable_fetch":
        service = UnreliableService(initial_failure_rate=0.7)
        resource = tool_input["resource"]

        config = RetryConfig(
            max_retries=4,
            initial_delay=0.5,  # Faster for demo
            max_delay=5.0,
            jitter=True
        )

        success, result, attempts = retry_with_backoff(
            lambda: service.call(resource),
            config=config,
            operation_name=f"fetch_{resource}"
        )

        return json.dumps({
            "success": success,
            "result": result if success else str(result),
            "attempts": attempts,
            "total_attempts": len(attempts)
        })

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def demonstrate_retry_strategies():
    """Show different retry strategies in action."""
    print("=" * 60)
    print("RETRY STRATEGIES: Exponential Backoff")
    print("=" * 60)
    print()

    # Demo 1: Basic exponential backoff
    print("DEMO 1: Exponential Backoff Calculation")
    print("-" * 40)

    config = RetryConfig(initial_delay=1.0, exponential_base=2.0, jitter=False)
    print("Config: initial_delay=1s, base=2x, no jitter")
    print()

    for attempt in range(5):
        delay = calculate_delay(attempt, config, ErrorType.TRANSIENT)
        print(f"  Attempt {attempt + 1}: wait {delay:.1f}s")

    print()

    # Demo 2: With jitter
    print("DEMO 2: With Jitter (Prevents Thundering Herd)")
    print("-" * 40)

    config_jitter = RetryConfig(initial_delay=1.0, exponential_base=2.0, jitter=True)
    print("Config: initial_delay=1s, base=2x, WITH jitter")
    print()

    for attempt in range(5):
        delays = [calculate_delay(attempt, config_jitter, ErrorType.TRANSIENT) for _ in range(3)]
        print(f"  Attempt {attempt + 1}: {delays[0]:.2f}s, {delays[1]:.2f}s, {delays[2]:.2f}s (varies each time)")

    print()

    # Demo 3: Error classification
    print("DEMO 3: Error Classification")
    print("-" * 40)

    test_errors = [
        Exception("429 Rate limit exceeded"),
        Exception("Connection timeout"),
        Exception("503 Service Unavailable"),
        Exception("400 Bad Request - invalid parameter"),
        Exception("Network connection reset"),
    ]

    for error in test_errors:
        error_type = classify_error(error)
        retry = "✅ RETRY" if should_retry(error_type) else "❌ NO RETRY"
        print(f"  {str(error)[:40]:40} → {error_type.value:12} → {retry}")

    print()

    # Demo 4: Live retry with actual calls
    print("DEMO 4: Live Retry Demonstration")
    print("-" * 40)
    print("Calling an unreliable service (70% initial failure rate)...")
    print()

    service = UnreliableService(initial_failure_rate=0.7)
    config = RetryConfig(max_retries=5, initial_delay=0.3, jitter=True)

    success, result, attempts = retry_with_backoff(
        lambda: service.call("stock_price"),
        config=config,
        operation_name="stock_price"
    )

    print()
    print(f"Final result: {'✅ SUCCESS' if success else '❌ FAILED'}")
    print(f"Total attempts: {len(attempts)}")
    print()
    print("Attempt log:")
    for a in attempts:
        status_icon = "✅" if a["status"] == "success" else "❌"
        print(f"  {status_icon} Attempt {a['attempt']}: {a['status']}")
        if "action" in a:
            print(f"     → {a['action']}")

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: Retry Strategy Patterns")
    print("=" * 60)
    print("""
KEY PATTERNS:

1. EXPONENTIAL BACKOFF
   ┌─────────────────────────────────────────────────────────┐
   │ Attempt 1: fail → wait 1s                               │
   │ Attempt 2: fail → wait 2s                               │
   │ Attempt 3: fail → wait 4s                               │
   │ Attempt 4: fail → wait 8s                               │
   │ Attempt 5: success!                                     │
   └─────────────────────────────────────────────────────────┘

   Why: Gives the service time to recover without hammering it.

2. JITTER
   ┌─────────────────────────────────────────────────────────┐
   │ Without jitter: 1000 clients all retry at 1s, 2s, 4s   │
   │ With jitter: clients retry at 1.1s, 0.9s, 1.3s, etc.   │
   └─────────────────────────────────────────────────────────┘

   Why: Prevents "thundering herd" where all clients retry simultaneously.

3. ERROR CLASSIFICATION
   ┌─────────────────────────────────────────────────────────┐
   │ 429 Rate Limit → RETRY (after longer wait)             │
   │ 503 Server Error → RETRY (service might recover)       │
   │ Timeout → RETRY (might have been a glitch)             │
   │ 400 Bad Request → DON'T RETRY (our fault, won't fix)   │
   │ 401 Unauthorized → DON'T RETRY (credentials wrong)     │
   └─────────────────────────────────────────────────────────┘

   Why: Some errors won't fix themselves no matter how long we wait.

4. MAX RETRIES + TIMEOUT
   - Don't retry forever
   - Have a maximum wait time per retry
   - Have a total timeout for the operation

PRODUCTION CONFIGURATION:

| Use Case         | Max Retries | Initial Delay | Max Delay |
|------------------|-------------|---------------|-----------|
| User-facing API  | 2-3         | 100ms         | 1s        |
| Background job   | 5-10        | 1s            | 60s       |
| Critical payment | 10+         | 500ms         | 30s       |
| Batch processing | 3           | 5s            | 5m        |

CIRCUIT BREAKER (Advanced):
If failures exceed threshold, stop trying entirely:
- 5 failures in 1 minute → circuit OPEN
- Wait 30 seconds
- Try one request → if success, circuit CLOSED
- If fail, back to OPEN

→ This completes error handling. Next: 04-tool-chaining/
""")

    # Save results
    with open("results/retry_results.json", "w") as f:
        json.dump({
            "demo_attempts": attempts,
            "final_success": success,
            "config": {
                "max_retries": config.max_retries,
                "initial_delay": config.initial_delay,
                "jitter": config.jitter
            }
        }, f, indent=2)

    print("\nResults saved to results/retry_results.json")


if __name__ == "__main__":
    demonstrate_retry_strategies()