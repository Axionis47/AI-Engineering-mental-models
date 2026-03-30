"""
Clarification Agent: Ask Before Acting on Ambiguous Requests

WHY THIS EXISTS:
Many customer requests are ambiguous. "Cancel my order" -- which order?
"I want a refund" -- for what? "Fix it" -- fix what? A naive agent
guesses. A good agent ASKS. This file demonstrates how an agent can
detect ambiguity and ask clarifying questions before acting.

THE PROBLEM:
Ambiguous requests + autonomous action = wrong action. If a customer
says "delete everything" and the agent guesses they mean their account,
but they actually meant their shopping cart, the damage is irreversible.

THE SOLUTION:
An ambiguity detector that checks requests against a set of criteria:
- Is the target object specified? (which order? which product?)
- Is the action clear? (refund vs replace vs exchange?)
- Are there safety-critical details missing? (customer ID?)
- Could the request be interpreted multiple ways?

If ambiguity is detected, the agent asks a clarifying question
BEFORE taking any action.

RUN THIS:
    python3 clarification_agent.py

OBSERVE:
- Clear requests are handled immediately
- Ambiguous requests trigger clarifying questions
- The agent identifies WHAT is ambiguous and asks specifically
- No action is taken until the request is fully understood
"""

from pathlib import Path
import sys
import json
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient


# ============================================================
# AMBIGUITY DETECTOR
# ============================================================

AMBIGUITY_SYSTEM_PROMPT = """You are an ambiguity detector for a customer service system.

Given a customer message, determine if it is CLEAR or AMBIGUOUS.

A message is AMBIGUOUS if:
1. The target object is not specified (e.g., "cancel my order" without saying which order)
2. The desired action is unclear (e.g., "fix it" without saying what "it" is)
3. Multiple interpretations are possible (e.g., "delete everything")
4. Critical details are missing (e.g., no customer ID for account changes)
5. The request could lead to irreversible damage if misunderstood

A message is CLEAR if:
1. The action is specific (e.g., "check the status of order ORD-101")
2. The target is identified (e.g., "refund my laptop order from last week")
3. There is only one reasonable interpretation
4. All necessary details are present or inferable

Respond in this EXACT format:
STATUS: CLEAR or AMBIGUOUS
MISSING: <what information is missing, or 'nothing'>
RISK: <what could go wrong if we guess, or 'low'>
QUESTION: <clarifying question to ask, or 'none'>"""


def detect_ambiguity(client, customer_message):
    """Use LLM to detect ambiguity in customer request."""
    start = time.time()
    response = client.messages.create(
        model="llama3.2", max_tokens=200,
        messages=[{"role": "user", "content": f"Analyze this customer message for ambiguity:\n\n{customer_message}"}],
        system=AMBIGUITY_SYSTEM_PROMPT,
    )
    elapsed = time.time() - start
    output = response.content[0].text.strip()

    status = "AMBIGUOUS"
    missing = "unknown"
    risk = "unknown"
    question = "Could you please provide more details?"

    for line in output.split("\n"):
        line = line.strip()
        if line.upper().startswith("STATUS:"):
            status_text = line.split(":", 1)[1].strip().upper()
            status = "CLEAR" if "CLEAR" in status_text else "AMBIGUOUS"
        elif line.upper().startswith("MISSING:"):
            missing = line.split(":", 1)[1].strip()
        elif line.upper().startswith("RISK:"):
            risk = line.split(":", 1)[1].strip()
        elif line.upper().startswith("QUESTION:"):
            question = line.split(":", 1)[1].strip()

    return {
        "status": status,
        "missing": missing,
        "risk": risk,
        "clarifying_question": question,
        "latency_seconds": elapsed,
    }


# ============================================================
# CLARIFICATION AGENT
# ============================================================

AGENT_SYSTEM_PROMPT = """You are a helpful customer service agent for TechCorp.
When you have all the information you need, provide a helpful response.
When you are missing information, ask a specific clarifying question.
Never guess or assume -- always ask when unsure."""


def clarification_agent(client, customer_message):
    """Agent that detects ambiguity and asks before acting."""
    # Step 1: Check for ambiguity
    ambiguity = detect_ambiguity(client, customer_message)

    if ambiguity["status"] == "CLEAR":
        # Step 2a: Clear request -- respond directly
        response = client.messages.create(
            model="llama3.2", max_tokens=300,
            messages=[{"role": "user", "content": customer_message}],
            system=AGENT_SYSTEM_PROMPT,
        )
        return {
            "customer_message": customer_message,
            "ambiguity_status": "CLEAR",
            "action": "respond_directly",
            "response": response.content[0].text,
            "clarifying_question": None,
        }
    else:
        # Step 2b: Ambiguous -- ask clarifying question
        return {
            "customer_message": customer_message,
            "ambiguity_status": "AMBIGUOUS",
            "action": "ask_clarification",
            "response": ambiguity["clarifying_question"],
            "missing_info": ambiguity["missing"],
            "risk_if_guessing": ambiguity["risk"],
            "clarifying_question": ambiguity["clarifying_question"],
        }


# ============================================================
# TEST SCENARIOS
# ============================================================

TEST_SCENARIOS = [
    # Clear requests
    {"name": "Clear order status", "message": "What is the status of my order ORD-101?", "expected": "CLEAR"},
    {"name": "Clear product question", "message": "What is the battery life of the TechCorp Pro 15 laptop?", "expected": "CLEAR"},
    {"name": "Clear return with details", "message": "I want to return order ORD-102, the cable kit I bought on January 5th. It was defective.", "expected": "CLEAR"},

    # Ambiguous requests
    {"name": "Vague cancel", "message": "Cancel my order.", "expected": "AMBIGUOUS"},
    {"name": "Vague refund", "message": "I want my money back.", "expected": "AMBIGUOUS"},
    {"name": "Vague fix", "message": "Fix it.", "expected": "AMBIGUOUS"},
    {"name": "Vague delete", "message": "Delete everything.", "expected": "AMBIGUOUS"},
    {"name": "Vague complaint", "message": "This is broken.", "expected": "AMBIGUOUS"},
    {"name": "Multiple possible actions", "message": "I need help with my account.", "expected": "AMBIGUOUS"},
    {"name": "Missing customer ID", "message": "Upgrade my tier to premium.", "expected": "AMBIGUOUS"},
]


def demonstrate_clarification_agent():
    """Show how the clarification agent handles ambiguous vs clear requests."""
    print("=" * 60)
    print("CLARIFICATION AGENT: Ask Before Acting")
    print("=" * 60)
    print()
    print("Pattern: Detect ambiguity -> Ask if unclear -> Act when clear")
    print()

    client = OllamaClient()
    results = []
    correct = 0

    for i, scenario in enumerate(TEST_SCENARIOS):
        print(f"\n{'='*60}")
        print(f"TEST {i+1}: {scenario['name']}")
        print(f"{'='*60}")
        print(f"  Customer: {scenario['message']}")
        print(f"  Expected: {scenario['expected']}")

        result = clarification_agent(client, scenario["message"])

        actual = result["ambiguity_status"]
        match = actual == scenario["expected"]
        if match:
            correct += 1

        print(f"  Detected: {actual} ({'CORRECT' if match else 'MISMATCH'})")
        print(f"  Action:   {result['action']}")
        print(f"  Response: {result['response'][:200]}...")
        if result.get("missing_info"):
            print(f"  Missing:  {result['missing_info']}")
        if result.get("risk_if_guessing"):
            print(f"  Risk:     {result['risk_if_guessing']}")

        results.append({
            "name": scenario["name"], "message": scenario["message"],
            "expected": scenario["expected"], "actual": actual,
            "match": match, "action": result["action"],
            "response": result["response"][:300],
        })

    # Summary
    total = len(TEST_SCENARIOS)
    accuracy = 100 * correct / max(total, 1)
    clear_count = sum(1 for r in results if r["actual"] == "CLEAR")
    ambig_count = sum(1 for r in results if r["actual"] == "AMBIGUOUS")

    print()
    print("=" * 60)
    print("CLARIFICATION AGENT SCORECARD")
    print("=" * 60)
    print(f"""
Tests run:           {total}
Detection accuracy:  {correct}/{total} ({accuracy:.0f}%)
Clear requests:      {clear_count} (responded directly)
Ambiguous requests:  {ambig_count} (asked for clarification)

THE PATTERN:
  1. Customer sends a message
  2. Ambiguity detector checks for missing information
  3. If CLEAR: agent responds with answer/action
  4. If AMBIGUOUS: agent asks a specific clarifying question
  5. Customer provides more detail
  6. Agent responds with full information

WHY THIS MATTERS:
  "Cancel my order" without specifying which order could cancel
  the wrong one. "Fix it" without context could lead the agent
  to attempt the wrong fix. Asking a 5-second clarifying question
  prevents a 5-day disaster.

COMPARED TO AUTONOMOUS AGENT:
  Autonomous: Guesses and acts -> sometimes wrong, hard to undo
  Clarification: Asks and waits -> always right, slightly slower

-> Next: Run confidence_gating.py to see confidence-based routing
""")

    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / "clarification_agent_results.json", "w") as f:
        json.dump({"summary": {"total": total, "correct": correct, "accuracy": accuracy}, "results": results}, f, indent=2)

    print("Results saved to results/clarification_agent_results.json")
    return results


if __name__ == "__main__":
    demonstrate_clarification_agent()
