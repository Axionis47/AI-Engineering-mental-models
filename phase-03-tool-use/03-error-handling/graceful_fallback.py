"""
Graceful Fallback: When Errors Are Expected

WHY THIS EXISTS:
This demonstrates how to handle failures gracefully:
- Errors become part of the conversation
- Agent adapts and finds alternatives
- User experience remains smooth

THE PATTERN:
Catch errors, inform the LLM, let it decide what to do.
The LLM becomes error-aware and can communicate appropriately.

RUN THIS:
    python3 graceful_fallback.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Errors caught and wrapped
- LLM informed of failures
- Agent provides helpful fallback responses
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
from typing import Optional
from dataclasses import dataclass

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# ============================================================
# TOOL RESULT WRAPPER
# ============================================================

@dataclass
class ToolResult:
    """Structured result from tool execution."""
    success: bool
    data: Optional[dict] = None
    error: Optional[str] = None
    error_type: Optional[str] = None
    suggestion: Optional[str] = None

    def to_json(self) -> str:
        """Convert to JSON for LLM consumption."""
        if self.success:
            return json.dumps({
                "success": True,
                "data": self.data
            })
        else:
            return json.dumps({
                "success": False,
                "error": self.error,
                "error_type": self.error_type,
                "suggestion": self.suggestion
            })


# ============================================================
# TOOLS WITH ERROR AWARENESS
# ============================================================

TOOLS = [
    {
        "name": "fetch_stock_price",
        "description": """Fetches current stock price from the market API.

May fail due to: network issues, rate limits, invalid symbols.
On failure, returns error details so you can inform the user appropriately.""",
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
        "description": """Fetches current weather from the weather API.

May fail due to: network issues, rate limits, invalid city names.
On failure, returns error details so you can inform the user appropriately.""",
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
        "name": "get_cached_data",
        "description": """Retrieves cached/historical data when live APIs fail.

Use this as a fallback when fetch_stock_price or fetch_weather fails.
Returns slightly older data but ensures user gets something useful.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "data_type": {
                    "type": "string",
                    "enum": ["stock", "weather"],
                    "description": "Type of cached data to retrieve"
                },
                "identifier": {
                    "type": "string",
                    "description": "Stock symbol or city name"
                }
            },
            "required": ["data_type", "identifier"]
        }
    }
]


class SimulatedAPI:
    """Simulates real-world API behavior with configurable failure rate."""

    def __init__(self, failure_rate: float = 0.5):
        self.failure_rate = failure_rate

    def maybe_fail(self):
        """Randomly fail to simulate real conditions."""
        if random.random() < self.failure_rate:
            error_types = [
                ("timeout", "Connection timed out after 30 seconds", "Try again in a moment"),
                ("rate_limit", "Rate limit exceeded", "Wait 60 seconds or use cached data"),
                ("server_error", "Service temporarily unavailable", "Try the fallback data source"),
            ]
            error_type, message, suggestion = random.choice(error_types)
            return error_type, message, suggestion
        return None


api = SimulatedAPI(failure_rate=0.6)


def graceful_fetch_stock(symbol: str) -> ToolResult:
    """Fetch stock price with graceful error handling."""
    failure = api.maybe_fail()

    if failure:
        error_type, message, suggestion = failure
        return ToolResult(
            success=False,
            error=message,
            error_type=error_type,
            suggestion=suggestion
        )

    return ToolResult(
        success=True,
        data={
            "symbol": symbol,
            "price": round(random.uniform(100, 500), 2),
            "change": f"{random.choice(['+', '-'])}{random.uniform(0, 5):.2f}%",
            "last_updated": "2024-01-15T10:30:00Z"
        }
    )


def graceful_fetch_weather(city: str) -> ToolResult:
    """Fetch weather with graceful error handling."""
    failure = api.maybe_fail()

    if failure:
        error_type, message, suggestion = failure
        return ToolResult(
            success=False,
            error=message,
            error_type=error_type,
            suggestion=suggestion
        )

    return ToolResult(
        success=True,
        data={
            "city": city,
            "temperature": f"{random.randint(10, 35)}°C",
            "condition": random.choice(["Sunny", "Cloudy", "Rainy"]),
            "humidity": f"{random.randint(30, 80)}%"
        }
    )


def get_cached_data(data_type: str, identifier: str) -> ToolResult:
    """Get cached data as fallback - always succeeds."""
    if data_type == "stock":
        return ToolResult(
            success=True,
            data={
                "symbol": identifier,
                "price": 150.00,  # Cached value
                "change": "N/A",
                "note": "Cached data from 1 hour ago. Live data temporarily unavailable.",
                "cached": True
            }
        )
    elif data_type == "weather":
        return ToolResult(
            success=True,
            data={
                "city": identifier,
                "temperature": "22°C",  # Cached value
                "condition": "Partly Cloudy",
                "note": "Cached data from 30 minutes ago. Live data temporarily unavailable.",
                "cached": True
            }
        )

    return ToolResult(
        success=False,
        error=f"Unknown data type: {data_type}",
        error_type="invalid_request",
        suggestion="Use 'stock' or 'weather' as data_type"
    )


def execute_tool_gracefully(tool_name: str, tool_input: dict) -> str:
    """Execute tool with graceful error handling."""

    if tool_name == "fetch_stock_price":
        result = graceful_fetch_stock(tool_input["symbol"])
        return result.to_json()

    elif tool_name == "fetch_weather":
        result = graceful_fetch_weather(tool_input["city"])
        return result.to_json()

    elif tool_name == "get_cached_data":
        result = get_cached_data(
            tool_input["data_type"],
            tool_input["identifier"]
        )
        return result.to_json()

    return json.dumps({
        "success": False,
        "error": f"Unknown tool: {tool_name}",
        "error_type": "invalid_tool"
    })


def ask_with_fallback(client: OllamaClient, question: str) -> dict:
    """
    Ask a question with graceful error handling.

    The LLM sees error details and can:
    1. Inform the user about the issue
    2. Try an alternative approach
    3. Use fallback data
    """
    messages = [{"role": "user", "content": question}]
    tool_calls = []

    system_prompt = """You are a helpful assistant with access to real-time data tools.

IMPORTANT: Tools may sometimes fail due to network issues or rate limits.
When a tool returns success: false, you should:
1. Check if there's a fallback option (like cached data)
2. If fallback exists, try using get_cached_data
3. If no fallback, apologize and explain the temporary issue
4. Never pretend you have data you don't have

Always be transparent about data freshness (live vs cached)."""

    max_turns = 5  # Prevent infinite loops

    for turn in range(max_turns):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            system=system_prompt,
            tools=TOOLS,
            messages=messages
        )

        if response.stop_reason == "end_turn":
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text += block.text
            return {
                "question": question,
                "tool_calls": tool_calls,
                "response": final_text,
                "turns": turn + 1
            }

        # Process tool calls
        assistant_content = response.content
        tool_results = []

        for block in assistant_content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input

                result = execute_tool_gracefully(tool_name, tool_input)
                result_data = json.loads(result)

                tool_calls.append({
                    "tool": tool_name,
                    "input": tool_input,
                    "result": result_data
                })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": tool_results})

    return {
        "question": question,
        "tool_calls": tool_calls,
        "response": "Max turns reached",
        "turns": max_turns
    }


def demonstrate_graceful_fallback():
    """Show how graceful error handling improves reliability."""
    print("=" * 60)
    print("GRACEFUL FALLBACK: Error-Aware Agents")
    print("=" * 60)
    print()
    print("Same 60% failure rate, but now errors are handled gracefully.")
    print("Watch how the agent adapts...")
    print()

    client = get_client()

    test_cases = [
        "What's the current stock price of Apple (AAPL)?",
        "What's the weather in Tokyo?",
        "Can you check both the Microsoft stock price and London weather?",
    ]

    results = []

    for question in test_cases:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print("-" * 40)

        result = ask_with_fallback(client, question)
        results.append(result)

        print(f"\nTool Calls ({len(result['tool_calls'])}):")
        for i, tc in enumerate(result["tool_calls"], 1):
            status = "✅" if tc["result"].get("success") else "⚠️ "
            print(f"  {i}. {status} {tc['tool']}({json.dumps(tc['input'])})")
            if not tc["result"].get("success"):
                print(f"      Error: {tc['result'].get('error')}")
                print(f"      Suggestion: {tc['result'].get('suggestion')}")

        print(f"\nAgent Response:")
        print(f"  {result['response'][:400]}...")
        print(f"\n  [Completed in {result['turns']} turn(s)]")

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: Graceful Fallback Strategy")
    print("=" * 60)
    print("""
WHAT CHANGED:

1. STRUCTURED ERROR RESPONSES
   Instead of: throw Exception("timeout")
   We return: {"success": false, "error": "...", "suggestion": "..."}

   The LLM can READ the error and DECIDE what to do.

2. FALLBACK OPTIONS
   Primary: fetch_stock_price (live data)
   Fallback: get_cached_data (stale but available)

   When live fails, agent tries cached.

3. ERROR-AWARE SYSTEM PROMPT
   "When a tool returns success: false, you should..."
   The LLM knows failures are normal and has a strategy.

4. TRANSPARENCY
   Agent says: "I couldn't get live data, but here's cached data from 30 min ago"
   User knows exactly what they're getting.

THE PATTERN:

┌──────────────────────────────────────────────────────────┐
│  1. Try primary tool                                     │
│  2. If success → use data                                │
│  3. If failure → check error type                        │
│  4. If recoverable → try fallback                        │
│  5. If not recoverable → inform user clearly             │
│  6. Never crash, never lie about data                    │
└──────────────────────────────────────────────────────────┘

BENEFITS:

| Aspect            | Naive          | Graceful         |
|-------------------|----------------|------------------|
| User Experience   | Crashes        | Smooth           |
| Data Availability | All or nothing | Degraded OK      |
| Trust            | Decreases       | Maintained       |
| Transparency     | "Error"         | "Here's why..."  |

→ Next: Run retry_strategies.py to see exponential backoff
""")

    # Save results
    with open("results/graceful_fallback_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/graceful_fallback_results.json")


if __name__ == "__main__":
    demonstrate_graceful_fallback()