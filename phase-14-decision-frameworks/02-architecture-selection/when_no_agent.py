"""
When No Agent Is Needed: The Power of Simplicity

WHY THIS EXISTS:
The most underrated skill in AI engineering is knowing when NOT to
use an agent. Many tasks that seem "agentic" are better solved with
a simple function call, a chain, or even a regex.

THE PATTERN:
For each task, we show:
1. The "agent" approach (complex, slow)
2. The "simple" approach (direct, fast)
And compare outcomes.

RUN THIS:
    python3 when_no_agent.py

OBSERVE:
- How agents add latency to trivial tasks
- How deterministic code beats probabilistic agents for structured tasks
- When to reach for an LLM vs when to use plain code
"""

from pathlib import Path
import sys
import json
import time
import re

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient


def get_client() -> OllamaClient:
    return OllamaClient()


# ============================================================
# TASK 1: Email Classification
# ============================================================

EMAILS = [
    {"subject": "Your invoice #12345 is ready", "body": "Please find attached your monthly invoice.", "expected": "billing"},
    {"subject": "Re: Meeting tomorrow at 3pm", "body": "Sounds good, see you there!", "expected": "meeting"},
    {"subject": "URGENT: Password reset required", "body": "Click here to reset your password immediately.", "expected": "security"},
    {"subject": "New feature request from client", "body": "The client wants dark mode added to the dashboard.", "expected": "feature_request"},
    {"subject": "Team lunch Friday", "body": "Who's in for pizza at noon?", "expected": "social"},
]

CATEGORIES = ["billing", "meeting", "security", "feature_request", "social", "other"]


def classify_with_agent(client: OllamaClient, email: dict) -> dict:
    """Use an LLM agent to classify the email."""
    start = time.perf_counter()
    response = client.messages.create(
        model="llama3.2",
        max_tokens=50,
        system=f"Classify this email into exactly one category: {', '.join(CATEGORIES)}. Respond with ONLY the category name, nothing else.",
        messages=[{"role": "user", "content": f"Subject: {email['subject']}\nBody: {email['body']}"}],
    )
    elapsed = (time.perf_counter() - start) * 1000
    return {"category": response.content[0].text.strip().lower(), "latency_ms": elapsed, "method": "agent"}


def classify_with_rules(email: dict) -> dict:
    """Use simple keyword rules to classify the email."""
    start = time.perf_counter()
    text = f"{email['subject']} {email['body']}".lower()

    rules = [
        ("billing", ["invoice", "payment", "receipt", "billing", "charge"]),
        ("meeting", ["meeting", "calendar", "schedule", "attend"]),
        ("security", ["password", "security", "reset", "unauthorized", "suspicious"]),
        ("feature_request", ["feature", "request", "enhancement", "add", "want"]),
        ("social", ["lunch", "happy hour", "birthday", "team event", "pizza"]),
    ]

    best_category = "other"
    best_score = 0
    for category, keywords in rules:
        score = sum(1 for kw in keywords if kw in text)
        if score > best_score:
            best_score = score
            best_category = category

    elapsed = (time.perf_counter() - start) * 1000
    return {"category": best_category, "latency_ms": elapsed, "method": "rules"}


# ============================================================
# TASK 2: Data Extraction (structured from structured)
# ============================================================

INVOICE_TEXT = """
Invoice #INV-2024-0892
Date: 2024-11-15
Company: Acme Corp
Amount: $4,250.00
Due: 2024-12-15
Status: Unpaid
"""


def extract_with_agent(client: OllamaClient, text: str) -> dict:
    """Use an LLM to extract structured data."""
    start = time.perf_counter()
    response = client.messages.create(
        model="llama3.2",
        max_tokens=200,
        system="Extract these fields from the invoice as JSON: invoice_number, date, company, amount, due_date, status. Respond with JSON only.",
        messages=[{"role": "user", "content": text}],
    )
    elapsed = (time.perf_counter() - start) * 1000
    return {"output": response.content[0].text.strip(), "latency_ms": elapsed, "method": "agent"}


def extract_with_regex(text: str) -> dict:
    """Use regex to extract structured data."""
    start = time.perf_counter()
    result = {
        "invoice_number": re.search(r"#([\w-]+)", text).group(1) if re.search(r"#([\w-]+)", text) else None,
        "date": re.search(r"Date:\s*(\S+)", text).group(1) if re.search(r"Date:\s*(\S+)", text) else None,
        "company": re.search(r"Company:\s*(.+)", text).group(1).strip() if re.search(r"Company:\s*(.+)", text) else None,
        "amount": re.search(r"Amount:\s*(\S+)", text).group(1) if re.search(r"Amount:\s*(\S+)", text) else None,
        "due_date": re.search(r"Due:\s*(\S+)", text).group(1) if re.search(r"Due:\s*(\S+)", text) else None,
        "status": re.search(r"Status:\s*(\S+)", text).group(1) if re.search(r"Status:\s*(\S+)", text) else None,
    }
    elapsed = (time.perf_counter() - start) * 1000
    return {"output": json.dumps(result, indent=2), "latency_ms": elapsed, "method": "regex"}


# ============================================================
# TASK 3: Simple Math
# ============================================================

def math_with_agent(client: OllamaClient, expression: str) -> dict:
    """Use an LLM to compute math."""
    start = time.perf_counter()
    response = client.messages.create(
        model="llama3.2",
        max_tokens=50,
        system="Compute the mathematical expression. Respond with ONLY the number.",
        messages=[{"role": "user", "content": f"What is {expression}?"}],
    )
    elapsed = (time.perf_counter() - start) * 1000
    return {"answer": response.content[0].text.strip(), "latency_ms": elapsed, "method": "agent"}


def math_with_code(expression: str) -> dict:
    """Use Python eval to compute math (safe subset)."""
    import ast
    start = time.perf_counter()
    try:
        tree = ast.parse(expression, mode="eval")
        # Only allow numbers and basic operations
        result = eval(compile(tree, "<string>", "eval"))
    except Exception:
        result = "error"
    elapsed = (time.perf_counter() - start) * 1000
    return {"answer": str(result), "latency_ms": elapsed, "method": "code"}


# ============================================================
# DEMONSTRATION
# ============================================================

def demonstrate_when_no_agent():
    """Show cases where agents are overkill."""
    print("=" * 60)
    print("WHEN NO AGENT IS NEEDED")
    print("=" * 60)
    print()

    client = get_client()
    results = {}

    # Task 1: Email Classification
    print("TASK 1: Email Classification")
    print("-" * 50)
    agent_correct = 0
    rules_correct = 0
    agent_total_ms = 0
    rules_total_ms = 0

    for email in EMAILS:
        agent_result = classify_with_agent(client, email)
        rules_result = classify_with_rules(email)

        agent_match = email["expected"] in agent_result["category"]
        rules_match = rules_result["category"] == email["expected"]
        if agent_match:
            agent_correct += 1
        if rules_match:
            rules_correct += 1
        agent_total_ms += agent_result["latency_ms"]
        rules_total_ms += rules_result["latency_ms"]

        print(f"  Email: {email['subject'][:40]}")
        print(f"    Agent: {agent_result['category']:20s} {'✅' if agent_match else '❌'} ({agent_result['latency_ms']:.0f}ms)")
        print(f"    Rules: {rules_result['category']:20s} {'✅' if rules_match else '❌'} ({rules_result['latency_ms']:.2f}ms)")

    print(f"\n  Agent: {agent_correct}/{len(EMAILS)} correct, {agent_total_ms:.0f}ms total")
    print(f"  Rules: {rules_correct}/{len(EMAILS)} correct, {rules_total_ms:.2f}ms total")
    speedup = agent_total_ms / max(rules_total_ms, 0.01)
    print(f"  Rules are {speedup:.0f}x faster")

    results["email_classification"] = {
        "agent_accuracy": agent_correct / len(EMAILS),
        "rules_accuracy": rules_correct / len(EMAILS),
        "agent_latency_ms": agent_total_ms,
        "rules_latency_ms": rules_total_ms,
        "speedup": speedup,
    }

    # Task 2: Data Extraction
    print(f"\n{'='*60}")
    print("TASK 2: Invoice Data Extraction")
    print("-" * 50)
    agent_ext = extract_with_agent(client, INVOICE_TEXT)
    regex_ext = extract_with_regex(INVOICE_TEXT)

    print(f"  Agent ({agent_ext['latency_ms']:.0f}ms):")
    print(f"    {agent_ext['output'][:200]}")
    print(f"  Regex ({regex_ext['latency_ms']:.2f}ms):")
    print(f"    {regex_ext['output'][:200]}")
    print(f"  Regex is {agent_ext['latency_ms'] / max(regex_ext['latency_ms'], 0.01):.0f}x faster")

    results["data_extraction"] = {
        "agent_latency_ms": agent_ext["latency_ms"],
        "regex_latency_ms": regex_ext["latency_ms"],
    }

    # Task 3: Simple Math
    print(f"\n{'='*60}")
    print("TASK 3: Simple Math (247 * 38)")
    print("-" * 50)
    expression = "247 * 38"
    expected = str(247 * 38)
    agent_math = math_with_agent(client, expression)
    code_math = math_with_code(expression)

    print(f"  Expected: {expected}")
    print(f"  Agent: {agent_math['answer']:20s} ({agent_math['latency_ms']:.0f}ms)")
    print(f"  Code:  {code_math['answer']:20s} ({code_math['latency_ms']:.2f}ms)")

    results["math"] = {
        "expected": expected,
        "agent_answer": agent_math["answer"],
        "code_answer": code_math["answer"],
        "agent_latency_ms": agent_math["latency_ms"],
        "code_latency_ms": code_math["latency_ms"],
    }

    # Summary
    print(f"\n{'='*60}")
    print("THE LESSON")
    print("=" * 60)
    print("""
USE AN AGENT WHEN:
  ✅ The task requires judgment (ambiguous inputs, creative output)
  ✅ The task requires tools (API calls, searches, computations)
  ✅ The task requires a loop (plan, act, reflect, retry)
  ✅ The task is too complex for rules

USE SIMPLE CODE WHEN:
  ✅ The input is structured (forms, tables, logs)
  ✅ The output is structured (JSON, categories, numbers)
  ✅ The logic is deterministic (math, routing, filtering)
  ✅ Latency matters (< 100ms required)
  ✅ Reliability matters (must be 100% correct)

THE ANTI-PATTERN:
  Using an LLM agent to do what a regex, a dictionary lookup,
  or a simple function could do in 0.1ms.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/when_no_agent_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("Results saved to results/when_no_agent_results.json")


if __name__ == "__main__":
    demonstrate_when_no_agent()
