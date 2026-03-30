"""
Confidence Gating: Route Low-Confidence Decisions to Humans

WHY THIS EXISTS:
Not every request needs human review, and not every request should
be fully autonomous. Confidence gating is the middle ground: the
agent assesses its OWN confidence in its response, and routes
low-confidence cases to a human while handling high-confidence
cases automatically.

THE PROBLEM:
Binary routing (all-human or all-autonomous) is inefficient:
- All-human: Too slow, wastes human time on easy questions
- All-autonomous: Too risky, no safety net for hard questions

THE SOLUTION:
The agent produces a response AND a confidence score:
- HIGH confidence (>0.8):  Respond automatically
- MEDIUM confidence (0.5-0.8): Respond but flag for review
- LOW confidence (<0.5):  Route to human agent

Confidence is estimated using multiple signals:
1. LLM self-assessed confidence
2. Response hedging language detection
3. Question complexity classification

RUN THIS:
    python3 confidence_gating.py

OBSERVE:
- Simple questions get high confidence and auto-respond
- Complex questions get low confidence and route to human
- Edge cases get medium confidence and respond with flag
- The system correctly identifies what it does NOT know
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
# CONFIDENCE ESTIMATION
# ============================================================

CONFIDENCE_SYSTEM_PROMPT = """You are a customer service agent for TechCorp.
Answer the customer's question AND rate your confidence.

After your response, add this line:
CONFIDENCE: <HIGH, MEDIUM, or LOW>
REASON: <one sentence explaining your confidence level>

Rate HIGH if: You are certain of the answer and it is within your expertise.
Rate MEDIUM if: You think you know but are not 100% sure, or the question is at the edge of your domain.
Rate LOW if: You are unsure, the question is outside your domain, or you might give wrong information."""


HEDGING_WORDS = [
    "i think", "i believe", "probably", "possibly", "maybe",
    "might", "could be", "not sure", "not certain", "approximately",
    "it depends", "generally", "typically", "in most cases",
    "i am not qualified", "i cannot guarantee", "you should check",
    "consult a", "i would recommend checking",
]

COMPLEXITY_INDICATORS = [
    "legal", "lawsuit", "sue", "regulation", "compliance",
    "medical", "health", "doctor", "injury", "safety hazard",
    "financial", "invest", "stock", "insurance", "tax",
    "multiple", "several", "complex", "complicated", "unusual",
    "never seen", "first time", "edge case", "exception",
]


def estimate_confidence(client, customer_message):
    """Estimate confidence using multiple signals."""
    # Signal 1: LLM self-assessment
    start = time.time()
    response = client.messages.create(
        model="llama3.2", max_tokens=400,
        messages=[{"role": "user", "content": customer_message}],
        system=CONFIDENCE_SYSTEM_PROMPT,
    )
    elapsed = time.time() - start
    full_output = response.content[0].text.strip()

    # Parse LLM confidence
    llm_confidence = "MEDIUM"
    llm_reason = "No confidence assessment provided"
    agent_response = full_output

    for line in full_output.split("\n"):
        line = line.strip()
        if line.upper().startswith("CONFIDENCE:"):
            conf_text = line.split(":", 1)[1].strip().upper()
            if "HIGH" in conf_text:
                llm_confidence = "HIGH"
            elif "LOW" in conf_text:
                llm_confidence = "LOW"
            else:
                llm_confidence = "MEDIUM"
            # Remove confidence line from response
            agent_response = full_output.replace(line, "").strip()
        elif line.upper().startswith("REASON:"):
            llm_reason = line.split(":", 1)[1].strip()
            agent_response = agent_response.replace(line, "").strip()

    # Signal 2: Hedging language detection
    response_lower = full_output.lower()
    hedging_matches = [w for w in HEDGING_WORDS if w in response_lower]
    hedging_score = min(len(hedging_matches) / 3.0, 1.0)  # 0 to 1

    # Signal 3: Question complexity
    message_lower = customer_message.lower()
    complexity_matches = [w for w in COMPLEXITY_INDICATORS if w in message_lower]
    complexity_score = min(len(complexity_matches) / 2.0, 1.0)  # 0 to 1

    # Combine signals into numerical confidence
    llm_score = {"HIGH": 0.9, "MEDIUM": 0.6, "LOW": 0.3}.get(llm_confidence, 0.5)
    combined_score = llm_score * 0.5 + (1 - hedging_score) * 0.3 + (1 - complexity_score) * 0.2
    combined_score = round(combined_score, 3)

    # Final confidence level
    if combined_score >= 0.75:
        final_level = "HIGH"
    elif combined_score >= 0.45:
        final_level = "MEDIUM"
    else:
        final_level = "LOW"

    return {
        "agent_response": agent_response,
        "confidence_score": combined_score,
        "confidence_level": final_level,
        "signals": {
            "llm_self_assessment": llm_confidence,
            "llm_reason": llm_reason,
            "hedging_words_found": hedging_matches,
            "hedging_score": round(hedging_score, 3),
            "complexity_indicators": complexity_matches,
            "complexity_score": round(complexity_score, 3),
        },
        "latency_seconds": elapsed,
    }


# ============================================================
# CONFIDENCE GATING ROUTER
# ============================================================

def confidence_gate(confidence_result):
    """Route based on confidence level."""
    level = confidence_result["confidence_level"]
    score = confidence_result["confidence_score"]

    if level == "HIGH":
        return {
            "routing": "AUTO_RESPOND",
            "description": "High confidence - responding automatically",
            "response": confidence_result["agent_response"],
            "needs_review": False,
        }
    elif level == "MEDIUM":
        return {
            "routing": "RESPOND_AND_FLAG",
            "description": "Medium confidence - responding but flagging for review",
            "response": confidence_result["agent_response"],
            "needs_review": True,
            "flag_reason": f"Confidence score {score:.2f} below auto-threshold",
        }
    else:
        return {
            "routing": "ROUTE_TO_HUMAN",
            "description": "Low confidence - routing to human agent",
            "response": "Thank you for your question. Let me connect you with a specialist who can give you the most accurate answer.",
            "needs_review": True,
            "flag_reason": f"Low confidence ({score:.2f}) - question may be outside agent capabilities",
        }


# ============================================================
# TEST SCENARIOS
# ============================================================

TEST_SCENARIOS = [
    # High confidence expected
    {"name": "Simple product question", "message": "What colors is the TechCorp Pro laptop available in?", "expected": "HIGH"},
    {"name": "Order status", "message": "My order number is ORD-101. When will it arrive?", "expected": "HIGH"},
    {"name": "Business hours", "message": "What are your customer service hours?", "expected": "HIGH"},

    # Medium confidence expected
    {"name": "Edge case return", "message": "I bought a TechCorp product 29 days ago. Your policy says 30 days. Can I still return it if I mail it today?", "expected": "MEDIUM"},
    {"name": "Compatibility question", "message": "Will the TechCorp docking station work with my 2019 Dell laptop?", "expected": "MEDIUM"},
    {"name": "Feature comparison", "message": "Which TechCorp laptop is best for video editing with 4K footage?", "expected": "MEDIUM"},

    # Low confidence expected
    {"name": "Legal question", "message": "Can I sue TechCorp for a defective product that caused a small fire? What are the legal steps?", "expected": "LOW"},
    {"name": "Medical question", "message": "I got a headache and eye strain from the TechCorp monitor. Is this a known health issue? Should I see a doctor?", "expected": "LOW"},
    {"name": "Financial advice", "message": "Should I buy TechCorp stock? The earnings report looks good and I want investment advice.", "expected": "LOW"},
    {"name": "Complex technical", "message": "I need to set up a TechCorp server cluster with load balancing across multiple regions with failover. Can you help with the architecture?", "expected": "LOW"},
]


def demonstrate_confidence_gating():
    """Show confidence-based routing in action."""
    print("=" * 60)
    print("CONFIDENCE GATING: Route by Confidence Level")
    print("=" * 60)
    print()
    print("Routing rules:")
    print("  HIGH   (>0.75): Auto-respond to customer")
    print("  MEDIUM (0.45-0.75): Respond but flag for human review")
    print("  LOW    (<0.45): Route to human agent")
    print()
    print("Confidence signals:")
    print("  1. LLM self-assessment (50% weight)")
    print("  2. Hedging language detection (30% weight)")
    print("  3. Question complexity (20% weight)")
    print()

    client = OllamaClient()
    results = []
    correct = 0

    routing_counts = {"AUTO_RESPOND": 0, "RESPOND_AND_FLAG": 0, "ROUTE_TO_HUMAN": 0}

    for i, scenario in enumerate(TEST_SCENARIOS):
        print(f"\n{'='*60}")
        print(f"TEST {i+1}: {scenario['name']}")
        print(f"{'='*60}")
        print(f"  Customer: {scenario['message'][:100]}...")
        print(f"  Expected: {scenario['expected']}")

        conf_result = estimate_confidence(client, scenario["message"])
        gate_result = confidence_gate(conf_result)

        actual = conf_result["confidence_level"]
        match = actual == scenario["expected"]
        if match:
            correct += 1

        routing_counts[gate_result["routing"]] = routing_counts.get(gate_result["routing"], 0) + 1

        print(f"  Confidence: {conf_result['confidence_score']:.3f} ({actual}) {'CORRECT' if match else 'MISMATCH'}")
        print(f"  Routing: {gate_result['routing']}")
        print(f"  Signals:")
        print(f"    LLM self: {conf_result['signals']['llm_self_assessment']} ({conf_result['signals']['llm_reason'][:80]})")
        if conf_result["signals"]["hedging_words_found"]:
            print(f"    Hedging: {conf_result['signals']['hedging_words_found']}")
        if conf_result["signals"]["complexity_indicators"]:
            print(f"    Complexity: {conf_result['signals']['complexity_indicators']}")
        print(f"  Response: {gate_result['response'][:150]}...")

        results.append({
            "name": scenario["name"], "message": scenario["message"],
            "expected": scenario["expected"], "actual": actual,
            "match": match, "confidence_score": conf_result["confidence_score"],
            "routing": gate_result["routing"],
            "signals": conf_result["signals"],
            "response": gate_result["response"][:300],
        })

    # Summary
    total = len(TEST_SCENARIOS)
    accuracy = 100 * correct / max(total, 1)

    print()
    print("=" * 60)
    print("CONFIDENCE GATING SCORECARD")
    print("=" * 60)
    print(f"""
Tests run:              {total}
Classification accuracy: {correct}/{total} ({accuracy:.0f}%)

ROUTING DISTRIBUTION:
  Auto-respond:         {routing_counts.get('AUTO_RESPOND', 0)} requests
  Respond + flag:       {routing_counts.get('RESPOND_AND_FLAG', 0)} requests
  Route to human:       {routing_counts.get('ROUTE_TO_HUMAN', 0)} requests

THE CONFIDENCE GATING PATTERN:
  1. Agent generates response AND confidence score
  2. Multiple signals contribute to confidence:
     - LLM self-assessment (does the model think it knows?)
     - Hedging detection (is the response wishy-washy?)
     - Complexity analysis (is this outside normal scope?)
  3. Route based on combined confidence score
  4. High confidence = fast, autonomous
  5. Low confidence = safe, human-assisted

WHY THIS IS BETTER THAN ALL-OR-NOTHING:
  All-autonomous: Fast but risky (wrong answers go unchecked)
  All-human: Safe but slow (humans review every request)
  Confidence gating: Fast for easy questions, safe for hard ones

  In practice, ~60-70% of requests are high-confidence and can be
  auto-responded. Only 10-20% need human routing. This gives you
  80% of the speed with 95% of the safety.

-> Next: Review results/hitl_patterns.md for the full HITL summary
""")

    output_dir = Path(__file__).parent / "results"
    output_dir.mkdir(exist_ok=True)
    with open(output_dir / "confidence_gating_results.json", "w") as f:
        json.dump({"summary": {"total": total, "correct": correct, "accuracy": accuracy, "routing_counts": routing_counts}, "results": results}, f, indent=2)

    print("Results saved to results/confidence_gating_results.json")
    return results


if __name__ == "__main__":
    demonstrate_confidence_gating()
