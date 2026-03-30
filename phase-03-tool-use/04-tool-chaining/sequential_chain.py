"""
Sequential Chain: Tool A → Tool B → Tool C

WHY THIS EXISTS:
Real tasks require multiple steps where each step
depends on the previous one's output.

THE PATTERN:
1. Tool A produces output X
2. Tool B uses X to produce output Y
3. Tool C uses Y to produce final result

RUN THIS:
    python3 sequential_chain.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Data flows between tools
- LLM orchestrates the sequence
- Final answer synthesizes all results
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

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# Multiple tools designed to work together
TOOLS = [
    {
        "name": "search_companies",
        "description": """Searches for companies matching criteria.

Returns company IDs, names, and basic info.
Use this first to find companies, then use other tools with the company ID.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "industry": {
                    "type": "string",
                    "description": "Industry to search. Examples: 'technology', 'healthcare', 'finance'"
                },
                "min_employees": {
                    "type": "integer",
                    "description": "Minimum number of employees"
                }
            },
            "required": ["industry"]
        }
    },
    {
        "name": "get_financials",
        "description": """Gets financial data for a specific company.

Requires company_id from search_companies.
Returns revenue, profit, growth rate.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "company_id": {
                    "type": "string",
                    "description": "Company ID from search_companies result"
                }
            },
            "required": ["company_id"]
        }
    },
    {
        "name": "get_stock_info",
        "description": """Gets stock market information for a company.

Requires company_id from search_companies.
Returns stock price, market cap, P/E ratio.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "company_id": {
                    "type": "string",
                    "description": "Company ID from search_companies result"
                }
            },
            "required": ["company_id"]
        }
    },
    {
        "name": "generate_report",
        "description": """Generates a summary report combining financial and stock data.

Call this AFTER getting financials and stock info.
Pass the data you've collected for analysis.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "company_name": {
                    "type": "string",
                    "description": "Name of the company"
                },
                "financials": {
                    "type": "object",
                    "description": "Financial data from get_financials"
                },
                "stock_info": {
                    "type": "object",
                    "description": "Stock data from get_stock_info"
                }
            },
            "required": ["company_name", "financials", "stock_info"]
        }
    }
]


# Simulated data
COMPANIES = {
    "tech": [
        {"id": "TECH001", "name": "InnovateTech Inc", "employees": 5000, "founded": 2010},
        {"id": "TECH002", "name": "CloudScale Systems", "employees": 2500, "founded": 2015},
        {"id": "TECH003", "name": "DataFlow Analytics", "employees": 800, "founded": 2018},
    ],
    "healthcare": [
        {"id": "HLTH001", "name": "MediCore Solutions", "employees": 3000, "founded": 2008},
        {"id": "HLTH002", "name": "BioGenix Labs", "employees": 1200, "founded": 2012},
    ],
    "finance": [
        {"id": "FIN001", "name": "CapitalWise Group", "employees": 4500, "founded": 2005},
        {"id": "FIN002", "name": "TrustBank Digital", "employees": 6000, "founded": 2000},
    ]
}

FINANCIALS = {
    "TECH001": {"revenue": "$850M", "profit": "$120M", "growth": "25%", "debt_ratio": 0.3},
    "TECH002": {"revenue": "$320M", "profit": "$45M", "growth": "40%", "debt_ratio": 0.2},
    "TECH003": {"revenue": "$95M", "profit": "$8M", "growth": "65%", "debt_ratio": 0.4},
    "HLTH001": {"revenue": "$620M", "profit": "$85M", "growth": "15%", "debt_ratio": 0.35},
    "HLTH002": {"revenue": "$180M", "profit": "$22M", "growth": "30%", "debt_ratio": 0.25},
    "FIN001": {"revenue": "$1.2B", "profit": "$200M", "growth": "10%", "debt_ratio": 0.5},
    "FIN002": {"revenue": "$2.1B", "profit": "$350M", "growth": "8%", "debt_ratio": 0.45},
}

STOCK_INFO = {
    "TECH001": {"price": "$145.50", "market_cap": "$12.5B", "pe_ratio": 28.5, "dividend": "0.5%"},
    "TECH002": {"price": "$78.20", "market_cap": "$4.2B", "pe_ratio": 35.2, "dividend": "0%"},
    "TECH003": {"price": "$42.00", "market_cap": "$1.1B", "pe_ratio": 52.0, "dividend": "0%"},
    "HLTH001": {"price": "$92.30", "market_cap": "$8.5B", "pe_ratio": 22.1, "dividend": "1.2%"},
    "HLTH002": {"price": "$55.80", "market_cap": "$2.8B", "pe_ratio": 31.5, "dividend": "0%"},
    "FIN001": {"price": "$125.00", "market_cap": "$15.0B", "pe_ratio": 18.5, "dividend": "2.5%"},
    "FIN002": {"price": "$88.40", "market_cap": "$22.0B", "pe_ratio": 15.2, "dividend": "3.0%"},
}


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a tool in the chain."""

    if tool_name == "search_companies":
        industry = tool_input["industry"].lower()
        min_employees = tool_input.get("min_employees", 0)

        # Map common terms to our categories
        industry_map = {
            "technology": "tech", "tech": "tech",
            "healthcare": "healthcare", "medical": "healthcare",
            "finance": "finance", "financial": "finance", "banking": "finance"
        }

        mapped_industry = industry_map.get(industry, industry)
        companies = COMPANIES.get(mapped_industry, [])

        # Filter by employee count
        filtered = [c for c in companies if c["employees"] >= min_employees]

        return json.dumps({
            "industry": industry,
            "found": len(filtered),
            "companies": filtered
        })

    elif tool_name == "get_financials":
        company_id = tool_input["company_id"]
        data = FINANCIALS.get(company_id)

        if data:
            return json.dumps({
                "company_id": company_id,
                "financials": data
            })
        return json.dumps({"error": f"No financial data for {company_id}"})

    elif tool_name == "get_stock_info":
        company_id = tool_input["company_id"]
        data = STOCK_INFO.get(company_id)

        if data:
            return json.dumps({
                "company_id": company_id,
                "stock": data
            })
        return json.dumps({"error": f"No stock data for {company_id}"})

    elif tool_name == "generate_report":
        company_name = tool_input["company_name"]
        financials = tool_input["financials"]
        stock_info = tool_input["stock_info"]

        # Generate analysis
        report = {
            "company": company_name,
            "generated_at": datetime.now().isoformat(),
            "summary": {
                "revenue": financials.get("revenue", "N/A"),
                "market_cap": stock_info.get("market_cap", "N/A"),
                "growth_rate": financials.get("growth", "N/A"),
                "pe_ratio": stock_info.get("pe_ratio", "N/A")
            },
            "analysis": f"Based on {financials.get('growth', 'N/A')} growth and P/E of {stock_info.get('pe_ratio', 'N/A')}, this company shows {'strong' if float(financials.get('growth', '0%').rstrip('%')) > 20 else 'moderate'} growth potential."
        }

        return json.dumps(report)

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def run_chain(client: OllamaClient, question: str) -> dict:
    """
    Run a multi-tool chain.

    The LLM will naturally chain tools as it needs data from each.
    """
    messages = [{"role": "user", "content": question}]
    tool_chain = []
    max_turns = 10

    system_prompt = """You are a financial analyst assistant with access to company databases.

When analyzing a company or industry:
1. First search for companies in the industry
2. Get financial data for relevant companies
3. Get stock information
4. Generate a comprehensive report

Always gather complete data before making recommendations."""

    for turn in range(max_turns):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system=system_prompt,
            tools=TOOLS,
            messages=messages
        )

        # Check if done
        if response.stop_reason == "end_turn":
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text += block.text
            return {
                "question": question,
                "tool_chain": tool_chain,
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

                result = execute_tool(tool_name, tool_input)

                tool_chain.append({
                    "step": len(tool_chain) + 1,
                    "tool": tool_name,
                    "input": tool_input,
                    "output": json.loads(result)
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
        "tool_chain": tool_chain,
        "response": "Max turns reached",
        "turns": max_turns
    }


def demonstrate_sequential_chain():
    """Show sequential tool chaining."""
    print("=" * 60)
    print("SEQUENTIAL CHAIN: Tool A → Tool B → Tool C")
    print("=" * 60)
    print()

    client = get_client()

    # Complex query requiring multiple tools
    question = """Analyze the top technology company by revenue.
    I want to know their financial health and stock performance.
    Give me a complete investment summary."""

    print(f"Question: {question}")
    print()
    print("Watching the chain unfold...")
    print("-" * 60)

    result = run_chain(client, question)

    # Show the chain
    print(f"\n📊 TOOL CHAIN ({len(result['tool_chain'])} steps):")
    print()

    for step in result["tool_chain"]:
        print(f"  Step {step['step']}: {step['tool']}")
        print(f"    Input: {json.dumps(step['input'])[:60]}...")

        # Show key output
        output = step['output']
        if "companies" in output:
            print(f"    Output: Found {output['found']} companies")
        elif "financials" in output:
            print(f"    Output: Revenue {output['financials']['revenue']}, Growth {output['financials']['growth']}")
        elif "stock" in output:
            print(f"    Output: Price {output['stock']['price']}, P/E {output['stock']['pe_ratio']}")
        elif "analysis" in output:
            print(f"    Output: Report generated")
        print()

    print("-" * 60)
    print(f"\n📝 FINAL RESPONSE:")
    print(f"{result['response'][:600]}...")

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: Sequential Chain Pattern")
    print("=" * 60)
    print(f"""
CHAIN EXECUTED:
{' → '.join([s['tool'] for s in result['tool_chain']])}

Total turns: {result['turns']}
Tools called: {len(result['tool_chain'])}

THE SEQUENTIAL CHAIN PATTERN:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│   "Analyze top tech company"                               │
│           │                                                 │
│           ▼                                                 │
│   ┌─────────────────┐                                      │
│   │ search_companies│ ──→ TECH001: InnovateTech           │
│   │ industry="tech" │                                      │
│   └────────┬────────┘                                      │
│            │ company_id="TECH001"                          │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ get_financials  │ ──→ revenue=$850M, growth=25%       │
│   │ id="TECH001"    │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ get_stock_info  │ ──→ price=$145.50, P/E=28.5        │
│   │ id="TECH001"    │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ generate_report │ ──→ Complete analysis               │
│   │ (all data)      │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   "Based on 25% growth and P/E of 28.5..."                │
│                                                             │
└─────────────────────────────────────────────────────────────┘

KEY OBSERVATIONS:

1. DATA DEPENDENCY
   Each tool needs data from the previous:
   - search → returns company_id
   - get_financials → needs company_id
   - get_stock_info → needs company_id
   - generate_report → needs all data

2. LLM ORCHESTRATES
   The LLM decides:
   - What to call next
   - What data to pass forward
   - When to stop and synthesize

3. CONTEXT ACCUMULATES
   Each step adds to the conversation:
   - Step 1: We know the companies
   - Step 2: We know the financials
   - Step 3: We know the stock info
   - Step 4: We have the full picture

4. EMERGENT WORKFLOW
   We didn't hardcode the order!
   The LLM figured out the logical sequence
   based on tool descriptions.

→ Next: Run research_agent.py for a full research workflow
""")

    # Save results
    with open("results/sequential_chain_results.json", "w") as f:
        json.dump(result, f, indent=2)

    print("\nResults saved to results/sequential_chain_results.json")


if __name__ == "__main__":
    demonstrate_sequential_chain()