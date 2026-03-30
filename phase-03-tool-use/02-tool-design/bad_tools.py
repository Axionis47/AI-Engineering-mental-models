"""
Bad Tool Design: Why Tool Schemas Matter

WHY THIS EXISTS:
This demonstrates how poor tool design leads to:
- Wrong tool selection
- Incorrect parameter values
- Confused model behavior
- Unreliable agent actions

THE ANTI-PATTERNS:
1. Vague descriptions
2. Ambiguous parameter names
3. Missing type information
4. No examples in descriptions

RUN THIS:
    python3 bad_tools.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Model picks wrong tools
- Parameters are misinterpreted
- Results are unreliable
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

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# ============================================================
# BAD TOOL DEFINITIONS
# ============================================================

BAD_TOOLS = [
    # Anti-pattern 1: Vague description
    {
        "name": "do_math",
        "description": "Does math stuff",  # What kind of math? What operations?
        "input_schema": {
            "type": "object",
            "properties": {
                "input": {  # Ambiguous name - what kind of input?
                    "type": "string",
                    "description": "The input"  # Useless description
                }
            },
            "required": ["input"]
        }
    },

    # Anti-pattern 2: Overlapping/confusing tools
    {
        "name": "get_info",
        "description": "Gets information",  # What information? From where?
        "input_schema": {
            "type": "object",
            "properties": {
                "thing": {  # What's a "thing"?
                    "type": "string",
                    "description": "The thing to get info about"
                }
            },
            "required": ["thing"]
        }
    },
    {
        "name": "lookup",
        "description": "Looks up stuff",  # How is this different from get_info?
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Query"  # A query for what?
                }
            },
            "required": ["query"]
        }
    },

    # Anti-pattern 3: Wrong types and missing constraints
    {
        "name": "convert",
        "description": "Converts things",
        "input_schema": {
            "type": "object",
            "properties": {
                "value": {
                    "type": "string",  # Should be number!
                    "description": "Value"
                },
                "from": {
                    "type": "string",
                    "description": "From"  # From what? Units? Format?
                },
                "to": {
                    "type": "string",
                    "description": "To"  # Same problem
                }
            },
            "required": ["value"]  # Missing required fields!
        }
    },

    # Anti-pattern 4: No structure in complex input
    {
        "name": "search",
        "description": "Searches",
        "input_schema": {
            "type": "object",
            "properties": {
                "q": {  # Cryptic abbreviation
                    "type": "string",
                    "description": "q"  # Completely unhelpful
                }
            },
            "required": ["q"]
        }
    }
]


def execute_bad_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a bad tool (simulated)."""
    # These tools are intentionally vague, so execution is unpredictable

    if tool_name == "do_math":
        # Try to parse and calculate, but input format is unclear
        try:
            result = eval(tool_input.get("input", "0"))
            return json.dumps({"result": result})
        except:
            return json.dumps({"error": "Could not understand input format"})

    elif tool_name == "get_info":
        return json.dumps({"info": f"Some info about {tool_input.get('thing', 'unknown')}"})

    elif tool_name == "lookup":
        return json.dumps({"result": f"Lookup result for {tool_input.get('query', 'unknown')}"})

    elif tool_name == "convert":
        # No idea what we're converting
        return json.dumps({
            "error": "Conversion failed - unclear units",
            "received": tool_input
        })

    elif tool_name == "search":
        return json.dumps({"results": []})

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def test_with_bad_tools(client: OllamaClient, question: str) -> dict:
    """Test a question with bad tools."""
    messages = [{"role": "user", "content": question}]

    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        tools=BAD_TOOLS,
        messages=messages
    )

    result = {
        "question": question,
        "tool_calls": [],
        "issues": []
    }

    for block in response.content:
        if block.type == "tool_use":
            tool_call = {
                "tool": block.name,
                "input": block.input
            }
            result["tool_calls"].append(tool_call)

            # Analyze the issues
            if block.name == "do_math":
                result["issues"].append("Used vague 'do_math' - unclear what operation")
            if block.name in ["get_info", "lookup"]:
                result["issues"].append(f"Chose between overlapping tools - picked '{block.name}'")
            if block.name == "convert" and "from" not in block.input:
                result["issues"].append("Missing required conversion units")
            if block.name == "search" and len(block.input.get("q", "")) < 3:
                result["issues"].append("Search query too short due to unclear schema")

        elif hasattr(block, "text"):
            result["response"] = block.text

    return result


def demonstrate_bad_tools():
    """Show how bad tool design causes problems."""
    print("=" * 60)
    print("BAD TOOL DESIGN: Why Schemas Matter")
    print("=" * 60)
    print()

    client = get_client()

    test_cases = [
        # Ambiguous math
        "What is 15% of 230?",

        # Overlapping tools
        "What's the weather in Paris?",

        # Unclear conversion
        "Convert 100 kilometers to miles",

        # Vague search
        "Find information about Python programming",
    ]

    results = []

    for question in test_cases:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print("-" * 40)

        result = test_with_bad_tools(client, question)
        results.append(result)

        if result["tool_calls"]:
            for tc in result["tool_calls"]:
                print(f"Tool called: {tc['tool']}")
                print(f"Input: {json.dumps(tc['input'], indent=2)}")
        else:
            print("No tool called!")

        if result["issues"]:
            print("\nISSUES DETECTED:")
            for issue in result["issues"]:
                print(f"  ⚠️  {issue}")

        if "response" in result:
            print(f"\nResponse: {result['response'][:200]}...")

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: Problems with Bad Tool Design")
    print("=" * 60)
    print("""
ANTI-PATTERNS DEMONSTRATED:

1. VAGUE DESCRIPTIONS
   ❌ "Does math stuff"
   - Model doesn't know what operations are supported
   - May try to use tool incorrectly
   - No confidence in tool capabilities

2. OVERLAPPING TOOLS
   ❌ "get_info" vs "lookup" vs "search"
   - Model picks arbitrarily between them
   - Inconsistent tool selection
   - Redundant functionality confuses

3. AMBIGUOUS PARAMETERS
   ❌ "input", "thing", "q"
   - No indication of expected format
   - Model guesses at structure
   - Leads to parsing errors

4. MISSING TYPE INFORMATION
   ❌ value: "string" (should be number)
   - Type coercion issues
   - Validation failures
   - Silent wrong behavior

5. NO EXAMPLES
   ❌ "The input"
   - Model can't learn expected format
   - Trial and error instead of correct first attempt

THE COST:
- Extra API calls from retries
- User frustration from errors
- Unpredictable agent behavior
- Hard to debug failures

→ Next: Run good_tools.py to see proper design
""")

    # Save results
    with open("results/bad_tools_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/bad_tools_results.json")


if __name__ == "__main__":
    demonstrate_bad_tools()