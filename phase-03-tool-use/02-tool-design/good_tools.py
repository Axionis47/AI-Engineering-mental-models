"""
Good Tool Design: Clear Schemas for Reliable Agents

WHY THIS EXISTS:
This demonstrates how proper tool design enables:
- Accurate tool selection
- Correct parameter formatting
- Predictable agent behavior
- Reliable execution

THE PATTERNS:
1. Specific, actionable descriptions
2. Clear parameter names with examples
3. Proper type definitions
4. Enum constraints where applicable

RUN THIS:
    python3 good_tools.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Model picks correct tools
- Parameters are well-formed
- Results are predictable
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
import math

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# ============================================================
# GOOD TOOL DEFINITIONS
# ============================================================

GOOD_TOOLS = [
    # Pattern 1: Specific, actionable description
    {
        "name": "calculate",
        "description": """Performs mathematical calculations including arithmetic, percentages, and common functions.

Supported operations:
- Basic arithmetic: +, -, *, /
- Percentages: Use format like '15% of 230' or '0.15 * 230'
- Powers: Use ** (e.g., '2**10')
- Square root: sqrt(x)
- Trigonometry: sin(x), cos(x), tan(x) (in radians)
- Logarithms: log(x), log10(x)

Returns the numerical result of the calculation.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "Mathematical expression to evaluate. Use Python syntax. Examples: '2847 * 3912', 'sqrt(144)', '0.15 * 230' for 15% of 230"
                }
            },
            "required": ["expression"]
        }
    },

    # Pattern 2: Clear separation of concerns
    {
        "name": "get_weather",
        "description": "Retrieves current weather conditions for a specific city. Returns temperature, conditions (sunny, cloudy, etc.), and humidity percentage.",
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {
                    "type": "string",
                    "description": "City name. Examples: 'Paris', 'New York', 'Tokyo', 'London'"
                },
                "units": {
                    "type": "string",
                    "enum": ["celsius", "fahrenheit"],
                    "description": "Temperature unit. Defaults to celsius if not specified."
                }
            },
            "required": ["city"]
        }
    },

    # Pattern 3: Proper types with enum constraints
    {
        "name": "convert_units",
        "description": "Converts values between different units of measurement. Supports length, weight, and temperature conversions.",
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {
                    "type": "number",
                    "description": "The numeric value to convert. Must be a number."
                },
                "from_unit": {
                    "type": "string",
                    "enum": ["kilometers", "miles", "meters", "feet", "kilograms", "pounds", "celsius", "fahrenheit"],
                    "description": "The unit to convert from."
                },
                "to_unit": {
                    "type": "string",
                    "enum": ["kilometers", "miles", "meters", "feet", "kilograms", "pounds", "celsius", "fahrenheit"],
                    "description": "The unit to convert to."
                }
            },
            "required": ["value", "from_unit", "to_unit"]
        }
    },

    # Pattern 4: Structured search with clear options
    {
        "name": "web_search",
        "description": "Searches the web for information on a topic. Returns a list of relevant results with titles and snippets. Use this for finding current information, facts, or exploring topics.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query. Be specific for better results. Examples: 'Python list comprehension tutorial', 'weather API free', 'latest AI research 2024'"
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results to return (1-10). Defaults to 5.",
                    "minimum": 1,
                    "maximum": 10
                },
                "search_type": {
                    "type": "string",
                    "enum": ["general", "news", "images", "academic"],
                    "description": "Type of search. Defaults to 'general'."
                }
            },
            "required": ["query"]
        }
    },

    # Pattern 5: Action-oriented tool with clear effects
    {
        "name": "send_email",
        "description": """Sends an email to the specified recipient. Use this when the user explicitly asks to send an email.

IMPORTANT: This action cannot be undone. Always confirm with the user before sending.

The email will be sent from the user's configured email account.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "to": {
                    "type": "string",
                    "description": "Recipient email address. Example: 'john@example.com'"
                },
                "subject": {
                    "type": "string",
                    "description": "Email subject line. Keep it concise and descriptive."
                },
                "body": {
                    "type": "string",
                    "description": "Email body content. Can include plain text."
                },
                "priority": {
                    "type": "string",
                    "enum": ["low", "normal", "high"],
                    "description": "Email priority. Defaults to 'normal'."
                }
            },
            "required": ["to", "subject", "body"]
        }
    }
]


def execute_good_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a well-designed tool."""

    if tool_name == "calculate":
        expression = tool_input.get("expression", "")
        try:
            # Safe math environment
            safe_dict = {
                "sqrt": math.sqrt, "pow": pow,
                "sin": math.sin, "cos": math.cos, "tan": math.tan,
                "log": math.log, "log10": math.log10,
                "pi": math.pi, "e": math.e,
                "abs": abs, "round": round,
            }
            result = eval(expression, {"__builtins__": {}}, safe_dict)
            return json.dumps({
                "success": True,
                "expression": expression,
                "result": result
            })
        except Exception as e:
            return json.dumps({
                "success": False,
                "expression": expression,
                "error": str(e)
            })

    elif tool_name == "get_weather":
        city = tool_input.get("city", "Unknown")
        units = tool_input.get("units", "celsius")

        # Simulated weather data
        weather_data = {
            "paris": {"temp_c": 18, "condition": "Partly cloudy", "humidity": 65},
            "new york": {"temp_c": 22, "condition": "Sunny", "humidity": 45},
            "tokyo": {"temp_c": 26, "condition": "Humid", "humidity": 80},
            "london": {"temp_c": 14, "condition": "Rainy", "humidity": 85},
        }

        data = weather_data.get(city.lower(), {"temp_c": 20, "condition": "Unknown", "humidity": 50})
        temp = data["temp_c"] if units == "celsius" else data["temp_c"] * 9/5 + 32
        unit_symbol = "°C" if units == "celsius" else "°F"

        return json.dumps({
            "success": True,
            "city": city,
            "temperature": f"{temp:.1f}{unit_symbol}",
            "condition": data["condition"],
            "humidity": f"{data['humidity']}%"
        })

    elif tool_name == "convert_units":
        value = tool_input.get("value", 0)
        from_unit = tool_input.get("from_unit", "")
        to_unit = tool_input.get("to_unit", "")

        # Conversion factors (to base unit, then to target)
        conversions = {
            ("kilometers", "miles"): lambda x: x * 0.621371,
            ("miles", "kilometers"): lambda x: x * 1.60934,
            ("meters", "feet"): lambda x: x * 3.28084,
            ("feet", "meters"): lambda x: x * 0.3048,
            ("kilograms", "pounds"): lambda x: x * 2.20462,
            ("pounds", "kilograms"): lambda x: x * 0.453592,
            ("celsius", "fahrenheit"): lambda x: x * 9/5 + 32,
            ("fahrenheit", "celsius"): lambda x: (x - 32) * 5/9,
        }

        key = (from_unit, to_unit)
        if key in conversions:
            result = conversions[key](value)
            return json.dumps({
                "success": True,
                "original": f"{value} {from_unit}",
                "converted": f"{result:.4f} {to_unit}",
                "value": result
            })
        elif from_unit == to_unit:
            return json.dumps({
                "success": True,
                "original": f"{value} {from_unit}",
                "converted": f"{value} {to_unit}",
                "value": value
            })
        else:
            return json.dumps({
                "success": False,
                "error": f"Cannot convert from {from_unit} to {to_unit}"
            })

    elif tool_name == "web_search":
        query = tool_input.get("query", "")
        num_results = tool_input.get("num_results", 5)
        search_type = tool_input.get("search_type", "general")

        # Simulated search results
        return json.dumps({
            "success": True,
            "query": query,
            "search_type": search_type,
            "results": [
                {"title": f"Result 1 for '{query}'", "snippet": "Relevant information..."},
                {"title": f"Result 2 for '{query}'", "snippet": "More details..."},
            ][:num_results]
        })

    elif tool_name == "send_email":
        return json.dumps({
            "success": True,
            "message": "Email sent successfully",
            "to": tool_input.get("to"),
            "subject": tool_input.get("subject")
        })

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def test_with_good_tools(client: OllamaClient, question: str) -> dict:
    """Test a question with good tools."""
    messages = [{"role": "user", "content": question}]
    tool_calls = []

    while True:
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            tools=GOOD_TOOLS,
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
                "response": final_text
            }

        # Process tool calls
        assistant_content = response.content
        tool_results = []

        for block in assistant_content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input

                result = execute_good_tool(tool_name, tool_input)

                tool_calls.append({
                    "tool": tool_name,
                    "input": tool_input,
                    "result": json.loads(result)
                })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": tool_results})


def demonstrate_good_tools():
    """Show how good tool design enables reliable agents."""
    print("=" * 60)
    print("GOOD TOOL DESIGN: Clear Schemas for Reliability")
    print("=" * 60)
    print()

    client = get_client()

    test_cases = [
        # Clear math
        "What is 15% of 230?",

        # Specific tool selection
        "What's the weather in Paris?",

        # Proper conversion
        "Convert 100 kilometers to miles",

        # Structured search
        "Find information about Python programming",
    ]

    results = []

    for question in test_cases:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print("-" * 40)

        result = test_with_good_tools(client, question)
        results.append(result)

        if result["tool_calls"]:
            for tc in result["tool_calls"]:
                print(f"\n✅ Tool: {tc['tool']}")
                print(f"   Input: {json.dumps(tc['input'], indent=2)}")
                print(f"   Result: {json.dumps(tc['result'], indent=2)}")
        else:
            print("No tool needed - answered from knowledge")

        print(f"\nFinal Response: {result['response'][:300]}...")

    # Comparison summary
    print()
    print("=" * 60)
    print("ANALYSIS: Good Tool Design Principles")
    print("=" * 60)
    print("""
DESIGN PRINCIPLES DEMONSTRATED:

1. SPECIFIC DESCRIPTIONS
   ✅ "Performs mathematical calculations including arithmetic,
      percentages, and common functions..."
   - Lists supported operations
   - Explains what it returns
   - Model knows exactly when to use it

2. CLEAR PARAMETER NAMES
   ✅ "expression", "city", "from_unit", "to_unit"
   - Self-documenting names
   - No ambiguity about purpose
   - Consistent naming convention

3. PROPER TYPES WITH CONSTRAINTS
   ✅ "type": "number" for numeric values
   ✅ "enum": ["celsius", "fahrenheit"] for valid options
   - Type safety at schema level
   - Model can't send invalid values
   - Clear range of acceptable inputs

4. EXAMPLES IN DESCRIPTIONS
   ✅ "Examples: '2847 * 3912', 'sqrt(144)', '0.15 * 230' for 15% of 230"
   - Shows expected format
   - Reduces trial and error
   - Model learns by example

5. ACTION CLARITY FOR SIDE EFFECTS
   ✅ "IMPORTANT: This action cannot be undone. Always confirm..."
   - Clear about consequences
   - Helps model be cautious
   - Better user experience

COMPARISON: Bad vs Good Tools

| Aspect            | Bad Tools         | Good Tools         |
|-------------------|-------------------|-------------------|
| Tool Selection    | Random/confused   | Precise           |
| Parameters        | Malformed         | Well-structured   |
| Error Rate        | High              | Low               |
| Retry Needed      | Often             | Rarely            |
| Debugging         | Difficult         | Easy              |

THE KEY INSIGHT:
Tool schemas are a contract between you and the LLM.
Clear contracts lead to reliable behavior.

→ Next: See 03-error-handling/ for graceful failure strategies
""")

    # Save results
    with open("results/good_tools_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/good_tools_results.json")


if __name__ == "__main__":
    demonstrate_good_tools()