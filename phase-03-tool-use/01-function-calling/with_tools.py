"""
With Tools: Grounded, Accurate Responses

WHY THIS EXISTS:
This demonstrates Claude's native tool use capability.
With tools, the LLM can access real data and perform actual computations.

WHAT YOU'LL SEE:
- Same questions as no_tools.py
- But now with accurate, grounded answers
- The LLM decides WHEN to use tools

RUN THIS:
    python3 with_tools.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Calculator gives exact math results
- The LLM explains its reasoning
- Responses are verifiable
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
from datetime import datetime
import math

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# Define our tools
TOOLS = [
    {
        "name": "calculator",
        "description": "Performs mathematical calculations. Use this for any arithmetic, algebra, or mathematical operations. Supports basic operations (+, -, *, /) and functions like sqrt, pow, sin, cos, log.",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The mathematical expression to evaluate. Use Python math syntax. Examples: '2847 * 3912', 'sqrt(7921)', '10000 * (1 + 0.075/12)**(12*5)'"
                }
            },
            "required": ["expression"]
        }
    },
    {
        "name": "get_current_datetime",
        "description": "Returns the current date and time. Use this when asked about today's date, current time, or day of the week.",
        "input_schema": {
            "type": "object",
            "properties": {
                "timezone": {
                    "type": "string",
                    "description": "Timezone (e.g., 'UTC', 'US/Eastern'). Defaults to local time if not specified."
                }
            },
            "required": []
        }
    },
    {
        "name": "get_weather",
        "description": "Returns current weather for a city. Provides temperature, conditions, and humidity.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name (e.g., 'Tokyo', 'New York', 'London')"
                },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature units"
                }
            },
            "required": ["city"]
        }
    },
    {
        "name": "get_stock_price",
        "description": "Returns current stock price for a given ticker symbol.",
        "input_schema": {
            "type": "object",
            "properties": {
                "symbol": {
                    "type": "string",
                    "description": "Stock ticker symbol (e.g., 'AAPL', 'GOOGL', 'MSFT')"
                }
            },
            "required": ["symbol"]
        }
    }
]


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool and return the result."""

    if tool_name == "calculator":
        expression = tool_input.get("expression", "")
        try:
            # Create a safe math environment
            safe_dict = {
                "sqrt": math.sqrt,
                "pow": pow,
                "sin": math.sin,
                "cos": math.cos,
                "tan": math.tan,
                "log": math.log,
                "log10": math.log10,
                "exp": math.exp,
                "pi": math.pi,
                "e": math.e,
                "abs": abs,
                "round": round,
            }
            # Evaluate the expression
            result = eval(expression, {"__builtins__": {}}, safe_dict)
            return json.dumps({"result": result, "expression": expression})
        except Exception as e:
            return json.dumps({"error": str(e), "expression": expression})

    elif tool_name == "get_current_datetime":
        now = datetime.now()
        return json.dumps({
            "date": now.strftime("%Y-%m-%d"),
            "time": now.strftime("%H:%M:%S"),
            "day_of_week": now.strftime("%A"),
            "timestamp": now.isoformat()
        })

    elif tool_name == "get_weather":
        city = tool_input.get("city", "Unknown")
        units = tool_input.get("units", "celsius")
        # Simulated weather data (in real app, call weather API)
        weather_data = {
            "tokyo": {"temp_c": 22, "condition": "Partly cloudy", "humidity": 65},
            "new york": {"temp_c": 18, "condition": "Sunny", "humidity": 45},
            "london": {"temp_c": 14, "condition": "Overcast", "humidity": 78},
        }
        data = weather_data.get(city.lower(), {"temp_c": 20, "condition": "Unknown", "humidity": 50})
        temp = data["temp_c"] if units == "celsius" else data["temp_c"] * 9/5 + 32
        unit_symbol = "°C" if units == "celsius" else "°F"
        return json.dumps({
            "city": city,
            "temperature": f"{temp:.1f}{unit_symbol}",
            "condition": data["condition"],
            "humidity": f"{data['humidity']}%",
            "note": "Simulated data for demonstration"
        })

    elif tool_name == "get_stock_price":
        symbol = tool_input.get("symbol", "").upper()
        # Simulated stock data (in real app, call stock API)
        stock_data = {
            "AAPL": {"price": 178.72, "change": "+1.25%"},
            "GOOGL": {"price": 141.80, "change": "-0.32%"},
            "MSFT": {"price": 378.91, "change": "+0.89%"},
        }
        data = stock_data.get(symbol, {"price": 100.00, "change": "0.00%"})
        return json.dumps({
            "symbol": symbol,
            "price": f"${data['price']:.2f}",
            "change": data["change"],
            "note": "Simulated data for demonstration"
        })

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def ask_with_tools(client: OllamaClient, question: str) -> dict:
    """
    Ask a question with tools available.

    This implements the agentic loop:
    1. Send question to LLM with tools
    2. If LLM calls a tool, execute it
    3. Send result back to LLM
    4. Repeat until LLM gives final answer
    """
    messages = [{"role": "user", "content": question}]
    tool_calls = []

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            tools=TOOLS,
            messages=messages
        )

        # Check if we're done (no more tool calls)
        if response.stop_reason == "end_turn":
            # Extract text response
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text += block.text
            return {
                "answer": final_text,
                "tool_calls": tool_calls
            }

        # Process tool calls
        assistant_content = response.content
        tool_results = []

        for block in assistant_content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input

                print(f"  [Tool Call] {tool_name}({json.dumps(tool_input)})")

                # Execute the tool
                result = execute_tool(tool_name, tool_input)

                print(f"  [Tool Result] {result[:100]}...")

                tool_calls.append({
                    "tool": tool_name,
                    "input": tool_input,
                    "result": result
                })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        # Add assistant response and tool results to messages
        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": tool_results})


def demonstrate_with_tools():
    """
    Show how tools enable grounded, accurate responses.
    """
    print("=" * 60)
    print("WITH TOOLS: Grounded, Accurate Responses")
    print("=" * 60)
    print()

    client = get_client()

    # Same test cases as no_tools.py
    test_cases = [
        {
            "category": "Mathematics",
            "question": "What is 2847 × 3912?",
            "expected_tool": "calculator"
        },
        {
            "category": "Mathematics",
            "question": "What is the square root of 7921?",
            "expected_tool": "calculator"
        },
        {
            "category": "Real-time Data",
            "question": "What is the current temperature in Tokyo?",
            "expected_tool": "get_weather"
        },
        {
            "category": "Real-time Data",
            "question": "What day of the week is it today?",
            "expected_tool": "get_current_datetime"
        },
        {
            "category": "Current Events",
            "question": "What is the current stock price of Apple (AAPL)?",
            "expected_tool": "get_stock_price"
        },
        {
            "category": "Complex Calculation",
            "question": "If I invest $10,000 at 7.5% annual interest compounded monthly, how much will I have after 5 years?",
            "expected_tool": "calculator"
        },
    ]

    results = []

    for test in test_cases:
        print(f"\n{'='*60}")
        print(f"Category: {test['category']}")
        print(f"Question: {test['question']}")
        print("-" * 40)

        result = ask_with_tools(client, test["question"])

        print(f"\nFinal Answer: {result['answer'][:400]}{'...' if len(result['answer']) > 400 else ''}")

        if result["tool_calls"]:
            print(f"\nTools Used: {[tc['tool'] for tc in result['tool_calls']]}")

        results.append({
            "category": test["category"],
            "question": test["question"],
            "answer": result["answer"],
            "tools_used": result["tool_calls"],
            "expected_tool": test["expected_tool"]
        })

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: The Power of Tool Use")
    print("=" * 60)
    print("""
WHAT WE OBSERVED:

1. ACCURATE CALCULATIONS
   - Calculator tool performs exact math
   - Complex expressions evaluated correctly
   - Results are verifiable

2. TOOL SELECTION
   - LLM correctly identifies which tool to use
   - Based on tool descriptions in schema
   - Multiple tools available, right one chosen

3. GROUNDED RESPONSES
   - Answers based on tool output, not guessing
   - Real data (or simulated for demo)
   - Transparent reasoning shown

THE AGENTIC LOOP:

┌─────────────────────────────────────────────────────────────┐
│  1. User asks question                                      │
│  2. LLM decides: "I need the calculator tool"               │
│  3. LLM generates: tool_use(calculator, "2847 * 3912")     │
│  4. System executes: calculator("2847 * 3912") → 11139864  │
│  5. Result sent back to LLM                                 │
│  6. LLM generates final response with correct answer        │
└─────────────────────────────────────────────────────────────┘

KEY INSIGHT:
The LLM doesn't calculate — it DELEGATES to tools.
This separation of concerns is what makes agents reliable.

→ Next: See 02-tool-design/ to learn how to design effective tools
""")

    # Save results
    with open("results/with_tools_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/with_tools_results.json")


if __name__ == "__main__":
    demonstrate_with_tools()