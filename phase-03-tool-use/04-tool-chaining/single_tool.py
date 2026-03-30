"""
Single Tool: The Building Block

WHY THIS EXISTS:
Before we chain tools, let's see how a single tool call works.
This is the atomic unit of agent action.

THE PATTERN:
User asks → LLM decides to use tool → Tool executes → LLM responds

This simple loop is the foundation for everything more complex.

RUN THIS:
    python3 single_tool.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- One question = one tool call (usually)
- LLM decides WHEN to use the tool
- LLM interprets the result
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

# Single focused tool
TOOLS = [
    {
        "name": "search_database",
        "description": """Searches a product database for items matching the query.

Returns up to 5 matching products with name, price, and availability.
Use this when the user asks about products, prices, or stock.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query. Examples: 'laptop', 'wireless headphones', 'gaming mouse'"
                },
                "max_results": {
                    "type": "integer",
                    "description": "Maximum results to return (1-5). Default: 3",
                    "minimum": 1,
                    "maximum": 5
                }
            },
            "required": ["query"]
        }
    }
]


# Simulated product database
PRODUCTS = [
    {"id": 1, "name": "UltraBook Pro 15", "category": "laptop", "price": 1299.99, "stock": 15},
    {"id": 2, "name": "BudgetBook 14", "category": "laptop", "price": 599.99, "stock": 42},
    {"id": 3, "name": "GamerBook X", "category": "laptop", "price": 1899.99, "stock": 8},
    {"id": 4, "name": "SoundMax Wireless", "category": "headphones", "price": 199.99, "stock": 67},
    {"id": 5, "name": "BassBoost Pro", "category": "headphones", "price": 349.99, "stock": 23},
    {"id": 6, "name": "QuietComfort Elite", "category": "headphones", "price": 449.99, "stock": 0},
    {"id": 7, "name": "ProClick Gaming Mouse", "category": "mouse", "price": 79.99, "stock": 156},
    {"id": 8, "name": "ErgoMouse Plus", "category": "mouse", "price": 59.99, "stock": 89},
]


def search_database(query: str, max_results: int = 3) -> list:
    """Search products matching the query."""
    query_lower = query.lower()
    matches = []

    for product in PRODUCTS:
        # Simple matching on name and category
        if query_lower in product["name"].lower() or query_lower in product["category"].lower():
            matches.append({
                "name": product["name"],
                "price": f"${product['price']:.2f}",
                "in_stock": product["stock"] > 0,
                "stock_count": product["stock"]
            })

    return matches[:max_results]


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute the tool and return result."""
    if tool_name == "search_database":
        results = search_database(
            tool_input["query"],
            tool_input.get("max_results", 3)
        )
        return json.dumps({
            "query": tool_input["query"],
            "results_count": len(results),
            "results": results
        })

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def single_tool_interaction(client: OllamaClient, question: str) -> dict:
    """
    Single tool interaction pattern.

    Flow:
    1. User asks question
    2. LLM decides if tool is needed
    3. If yes: call tool → get result → LLM interprets
    4. If no: LLM answers directly
    """
    messages = [{"role": "user", "content": question}]

    # First LLM call - decide if tool is needed
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1000,
        tools=TOOLS,
        messages=messages
    )

    interaction = {
        "question": question,
        "tool_used": False,
        "tool_details": None,
        "response": ""
    }

    # Check if LLM wants to use a tool
    if response.stop_reason == "tool_use":
        for block in response.content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input

                # Execute the tool
                tool_result = execute_tool(tool_name, tool_input)

                interaction["tool_used"] = True
                interaction["tool_details"] = {
                    "name": tool_name,
                    "input": tool_input,
                    "output": json.loads(tool_result)
                }

                # Send result back to LLM for interpretation
                messages.append({"role": "assistant", "content": response.content})
                messages.append({
                    "role": "user",
                    "content": [{
                        "type": "tool_result",
                        "tool_use_id": block.id,
                        "content": tool_result
                    }]
                })

                # Get final response
                final_response = client.messages.create(
                    model="claude-sonnet-4-20250514",
                    max_tokens=1000,
                    tools=TOOLS,
                    messages=messages
                )

                for final_block in final_response.content:
                    if hasattr(final_block, "text"):
                        interaction["response"] = final_block.text
                break
    else:
        # LLM answered without tool
        for block in response.content:
            if hasattr(block, "text"):
                interaction["response"] = block.text

    return interaction


def demonstrate_single_tool():
    """Show single tool pattern."""
    print("=" * 60)
    print("SINGLE TOOL: The Atomic Unit of Agent Action")
    print("=" * 60)
    print()

    client = get_client()

    test_cases = [
        # Should use tool
        "What laptops do you have?",
        "Do you have any headphones in stock?",
        "Show me your gaming accessories",

        # Might not need tool
        "What's your return policy?",
    ]

    results = []

    for question in test_cases:
        print(f"\n{'='*60}")
        print(f"Question: {question}")
        print("-" * 40)

        interaction = single_tool_interaction(client, question)
        results.append(interaction)

        if interaction["tool_used"]:
            print(f"\n🔧 Tool Used: {interaction['tool_details']['name']}")
            print(f"   Input: {json.dumps(interaction['tool_details']['input'])}")
            print(f"   Found: {interaction['tool_details']['output']['results_count']} results")
        else:
            print("\n💭 No tool needed - answered from knowledge")

        print(f"\n📝 Response:\n   {interaction['response'][:300]}...")

    # Summary
    tool_used_count = sum(1 for r in results if r["tool_used"])

    print()
    print("=" * 60)
    print("ANALYSIS: Single Tool Pattern")
    print("=" * 60)
    print(f"""
RESULTS:
- Questions asked: {len(results)}
- Tool calls made: {tool_used_count}
- Direct answers: {len(results) - tool_used_count}

THE SINGLE TOOL PATTERN:

┌─────────────────────────────────────────────────────────────┐
│                    SINGLE TOOL LOOP                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│   User: "What laptops do you have?"                        │
│           │                                                 │
│           ▼                                                 │
│   ┌─────────────────┐                                      │
│   │  LLM Decides:   │                                      │
│   │  "I need data"  │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ Tool: search_db │ ──→ [{laptop1}, {laptop2}, ...]     │
│   │ query="laptop"  │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ LLM Interprets: │                                      │
│   │ "We have 3      │                                      │
│   │  laptops..."    │                                      │
│   └─────────────────┘                                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘

KEY OBSERVATIONS:

1. LLM DECIDES
   The LLM looks at the question and decides:
   - "Do I need external data?" → Use tool
   - "Can I answer from knowledge?" → Answer directly

2. TOOL IS JUST DATA
   The tool returns raw data.
   The LLM interprets it for the user.
   This separation is powerful!

3. TWO LLM CALLS
   - Call 1: Decide & generate tool call
   - Call 2: Interpret result & respond

WHY THIS MATTERS:
This simple pattern is the building block for:
- Sequential chains (A → B → C)
- Parallel execution
- Complex multi-step reasoning

→ Next: Run sequential_chain.py to see tools working together
""")

    # Save results
    with open("results/single_tool_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/single_tool_results.json")


if __name__ == "__main__":
    demonstrate_single_tool()