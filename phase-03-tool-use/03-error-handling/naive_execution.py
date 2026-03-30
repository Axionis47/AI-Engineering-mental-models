"""
Naive Execution: When Things Go Wrong

WHY THIS EXISTS:
This demonstrates what happens when we don't handle errors:
- Crashes halt the entire agent
- Users get cryptic error messages
- No recovery, no alternatives

THE PROBLEM:
Real tools fail. Networks timeout. APIs rate-limit.
Naive execution treats every failure as fatal.

RUN THIS:
    python3 naive_execution.py

OBSERVE:
- Tool failures crash execution
- No graceful degradation
- Poor user experience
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

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# ============================================================
# UNRELIABLE TOOLS (Simulating Real-World Failures)
# ============================================================

TOOLS = [
    {
        "name": "fetch_stock_price",
        "description": "Fetches current stock price from the market API.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Stock ticker symbol (e.g., 'AAPL', 'GOOGL')"
                }
            },
            "required": ["symbol"]
        }
    },
    {
        "name": "fetch_weather",
        "description": "Fetches current weather from the weather API.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "send_notification",
        "description": "Sends a notification to the user's device.",
        "input_schema": {
            "type": "object",
            "properties": {
                "message": {
                    "type": "string",
                    "description": "Notification message"
                }
            },
            "required": ["message"]
        }
    }
]


class UnreliableAPI:
    """Simulates real-world API unreliability."""

    def __init__(self, failure_rate: float = 0.5):
        self.failure_rate = failure_rate
        self.call_count = 0

    def maybe_fail(self, failure_type: str):
        """Randomly fail to simulate real conditions."""
        self.call_count += 1

        if random.random() < self.failure_rate:
            failures = {
                "timeout": TimeoutError("Connection timed out after 30 seconds"),
                "rate_limit": Exception("Rate limit exceeded. Try again in 60 seconds."),
                "server_error": Exception("500 Internal Server Error"),
                "not_found": Exception("404 Resource Not Found"),
                "auth_error": Exception("401 Unauthorized - API key invalid"),
            }
            raise failures.get(failure_type, Exception("Unknown error"))


# Global unreliable API
unreliable_api = UnreliableAPI(failure_rate=0.6)  # 60% failure rate!


def naive_fetch_stock(symbol: str) -> dict:
    """Fetch stock price - NO ERROR HANDLING."""
    unreliable_api.maybe_fail("timeout")

    # If we get here, return data
    return {
        "symbol": symbol,
        "price": round(random.uniform(100, 500), 2),
        "change": f"{random.choice(['+', '-'])}{random.uniform(0, 5):.2f}%"
    }


def naive_fetch_weather(city: str) -> dict:
    """Fetch weather - NO ERROR HANDLING."""
    unreliable_api.maybe_fail("rate_limit")

    return {
        "city": city,
        "temperature": f"{random.randint(10, 35)}°C",
        "condition": random.choice(["Sunny", "Cloudy", "Rainy"])
    }


def naive_send_notification(message: str) -> dict:
    """Send notification - NO ERROR HANDLING."""
    unreliable_api.maybe_fail("server_error")

    return {
        "status": "sent",
        "message": message
    }


def naive_execute_tool(tool_name: str, tool_input: dict) -> str:
    """
    NAIVE EXECUTION: No error handling at all.

    If anything fails, it crashes.
    """
    if tool_name == "fetch_stock_price":
        result = naive_fetch_stock(tool_input["symbol"])
        return json.dumps(result)

    elif tool_name == "fetch_weather":
        result = naive_fetch_weather(tool_input["city"])
        return json.dumps(result)

    elif tool_name == "send_notification":
        result = naive_send_notification(tool_input["message"])
        return json.dumps(result)

    raise ValueError(f"Unknown tool: {tool_name}")


def demonstrate_naive_execution():
    """Show what happens without error handling."""
    print("=" * 60)
    print("NAIVE EXECUTION: No Error Handling")
    print("=" * 60)
    print()
    print("We'll try to execute tools with a 60% failure rate.")
    print("Watch what happens when things go wrong...")
    print()

    client = get_client()

    test_cases = [
        "What's the current stock price of Apple (AAPL)?",
        "What's the weather in Tokyo?",
        "Send me a notification saying 'Hello!'",
    ]

    results = []

    for question in test_cases:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print("-" * 40)

        # Get LLM to decide which tool to use
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            tools=TOOLS,
            messages=[{"role": "user", "content": question}]
        )

        result = {
            "question": question,
            "success": False,
            "error": None,
            "attempts": 1
        }

        for block in response.content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input

                print(f"Tool: {tool_name}")
                print(f"Input: {json.dumps(tool_input)}")

                # NAIVE: Just try to execute, no error handling
                try:
                    tool_result = naive_execute_tool(tool_name, tool_input)
                    print(f"✅ Result: {tool_result}")
                    result["success"] = True
                    result["result"] = tool_result

                except TimeoutError as e:
                    print(f"💥 CRASH: {e}")
                    print("   Agent execution halted!")
                    print("   User sees: 'Something went wrong. Please try again.'")
                    result["error"] = str(e)

                except Exception as e:
                    print(f"💥 CRASH: {e}")
                    print("   Agent execution halted!")
                    print("   User sees: 'An error occurred.'")
                    result["error"] = str(e)

        results.append(result)

    # Summary
    successes = sum(1 for r in results if r["success"])

    print()
    print("=" * 60)
    print("ANALYSIS: The Cost of No Error Handling")
    print("=" * 60)
    print(f"""
RESULTS:
- Successful: {successes}/{len(results)}
- Failed: {len(results) - successes}/{len(results)}

WHAT WENT WRONG:

1. CRASHES HALT EVERYTHING
   When a tool fails, the entire agent stops.
   No partial results, no alternatives, nothing.

2. CRYPTIC ERROR MESSAGES
   User sees: "Something went wrong"
   User thinks: "What did I do wrong?"
   Reality: Network hiccup, not their fault

3. NO RECOVERY ATTEMPT
   First failure = game over
   No retry, no fallback, no degradation

4. POOR USER EXPERIENCE
   User has to manually retry
   May give up entirely
   Trust in the agent decreases

REAL-WORLD FAILURE RATES:

| Service          | Typical Availability | Meaning                    |
|------------------|---------------------|----------------------------|
| Cloud APIs       | 99.9%               | ~8.7 hours downtime/year   |
| Network calls    | 95-99%              | 1-5% failures expected     |
| Rate limits      | Varies              | Burst traffic = failures   |
| Third-party APIs | 99-99.9%            | Can't control their uptime |

AT SCALE:
If you make 1000 API calls/day at 99% reliability:
→ ~10 failures per day
→ 10 crashed agent sessions
→ 10 frustrated users

THE SOLUTION:
→ Next: Run graceful_fallback.py to see proper error handling
""")

    # Save results
    with open("results/naive_execution_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/naive_execution_results.json")


if __name__ == "__main__":
    demonstrate_naive_execution()