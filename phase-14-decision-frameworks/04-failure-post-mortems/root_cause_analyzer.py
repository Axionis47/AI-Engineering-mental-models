"""
Root Cause Analyzer: From Symptoms to Diagnosis

WHY THIS EXISTS:
When an AI system fails, the symptoms are visible but the root cause
is hidden. This tool maps common symptoms to likely root causes,
helping you diagnose faster.

THE APPROACH:
- Define a taxonomy of symptoms and root causes
- Map symptoms → probable root causes with confidence scores
- Use the LLM to analyze a described failure and identify patterns

RUN THIS:
    python3 root_cause_analyzer.py

OBSERVE:
- How different symptoms point to the same root cause
- How root causes cluster into categories
- The diagnostic questions that disambiguate causes
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient


# ============================================================
# SYMPTOM → ROOT CAUSE MAPPING
# ============================================================

SYMPTOM_MAP = {
    "high_latency": {
        "description": "Responses take too long (> 5 seconds)",
        "probable_causes": [
            {"cause": "Too many LLM calls per request", "probability": 0.35, "category": "architecture"},
            {"cause": "Agent loop running too many iterations", "probability": 0.25, "category": "guardrails"},
            {"cause": "Slow tool/API calls", "probability": 0.20, "category": "infrastructure"},
            {"cause": "Oversized context (too many tokens)", "probability": 0.15, "category": "context"},
            {"cause": "Model too large for hardware", "probability": 0.05, "category": "infrastructure"},
        ],
        "diagnostic_questions": [
            "How many LLM calls per request (check logs)?",
            "Is there a loop? How many iterations average?",
            "What's the P95 latency of tool calls?",
            "How large is the prompt (token count)?",
        ],
    },
    "wrong_answers": {
        "description": "Model gives incorrect or irrelevant answers",
        "probable_causes": [
            {"cause": "Missing relevant context (RAG retrieval failure)", "probability": 0.30, "category": "retrieval"},
            {"cause": "Hallucination (no grounding in facts)", "probability": 0.25, "category": "architecture"},
            {"cause": "Poor prompt design", "probability": 0.20, "category": "prompting"},
            {"cause": "Model lacks domain knowledge", "probability": 0.15, "category": "model"},
            {"cause": "Context window overflow (relevant info dropped)", "probability": 0.10, "category": "context"},
        ],
        "diagnostic_questions": [
            "Is the answer grounded in retrieved documents?",
            "Does the model have access to the needed information?",
            "Is the prompt clear about what's expected?",
            "Is the context window being exceeded?",
        ],
    },
    "inconsistent_outputs": {
        "description": "Same input gives different outputs each time",
        "probable_causes": [
            {"cause": "Temperature too high", "probability": 0.30, "category": "configuration"},
            {"cause": "Non-deterministic tool results", "probability": 0.25, "category": "tools"},
            {"cause": "Context assembly varies between calls", "probability": 0.20, "category": "context"},
            {"cause": "Agent loop takes different paths", "probability": 0.15, "category": "architecture"},
            {"cause": "Race condition in concurrent processing", "probability": 0.10, "category": "infrastructure"},
        ],
        "diagnostic_questions": [
            "What temperature are you using?",
            "Do tool calls return different results each time?",
            "Is the context assembled identically each time?",
            "Is there an agent loop with branching logic?",
        ],
    },
    "cost_spikes": {
        "description": "Unexpected high costs on certain requests",
        "probable_causes": [
            {"cause": "Agent loop without iteration limit", "probability": 0.35, "category": "guardrails"},
            {"cause": "Retry storm (cascading retries)", "probability": 0.25, "category": "reliability"},
            {"cause": "Oversized context being re-sent each turn", "probability": 0.20, "category": "context"},
            {"cause": "Multi-agent with excessive inter-agent calls", "probability": 0.15, "category": "architecture"},
            {"cause": "No per-request cost cap", "probability": 0.05, "category": "guardrails"},
        ],
        "diagnostic_questions": [
            "Is there a max iteration limit on agent loops?",
            "What's the retry configuration?",
            "How large is the context being sent per call?",
            "How many agents are involved per request?",
        ],
    },
    "safety_violations": {
        "description": "Model produces harmful, biased, or inappropriate content",
        "probable_causes": [
            {"cause": "No output filtering/guardrails", "probability": 0.30, "category": "safety"},
            {"cause": "Prompt injection attack", "probability": 0.25, "category": "safety"},
            {"cause": "Training data bias surfacing", "probability": 0.20, "category": "model"},
            {"cause": "User found jailbreak", "probability": 0.15, "category": "safety"},
            {"cause": "Tool returns dangerous content unfiltered", "probability": 0.10, "category": "tools"},
        ],
        "diagnostic_questions": [
            "Are there input/output guardrails?",
            "Does the user input get sanitized?",
            "Is tool output filtered before showing to users?",
            "Is there a content policy?",
        ],
    },
}


def analyze_symptoms(reported_symptoms: list) -> dict:
    """Given a list of symptoms, identify probable root causes."""
    cause_scores = {}

    for symptom_key in reported_symptoms:
        if symptom_key not in SYMPTOM_MAP:
            continue

        symptom = SYMPTOM_MAP[symptom_key]
        for cause_info in symptom["probable_causes"]:
            cause = cause_info["cause"]
            if cause not in cause_scores:
                cause_scores[cause] = {
                    "total_score": 0,
                    "category": cause_info["category"],
                    "supporting_symptoms": [],
                }
            cause_scores[cause]["total_score"] += cause_info["probability"]
            cause_scores[cause]["supporting_symptoms"].append(symptom_key)

    # Sort by score
    ranked = sorted(cause_scores.items(), key=lambda x: x[1]["total_score"], reverse=True)
    return {"ranked_causes": ranked}


def demonstrate_root_cause_analyzer():
    """Run analysis on example failure scenarios."""
    print("=" * 60)
    print("ROOT CAUSE ANALYZER")
    print("=" * 60)
    print()

    scenarios = [
        {
            "name": "Production outage: slow and wrong",
            "symptoms": ["high_latency", "wrong_answers"],
        },
        {
            "name": "Cost overrun: expensive and inconsistent",
            "symptoms": ["cost_spikes", "inconsistent_outputs"],
        },
        {
            "name": "Safety incident: wrong and dangerous",
            "symptoms": ["wrong_answers", "safety_violations"],
        },
        {
            "name": "Everything is broken",
            "symptoms": ["high_latency", "wrong_answers", "cost_spikes", "inconsistent_outputs"],
        },
    ]

    all_results = []

    for scenario in scenarios:
        print(f"{'─'*60}")
        print(f"SCENARIO: {scenario['name']}")
        print(f"Reported symptoms: {', '.join(scenario['symptoms'])}")
        print()

        analysis = analyze_symptoms(scenario["symptoms"])

        print("  PROBABLE ROOT CAUSES (ranked by confidence):")
        for i, (cause, info) in enumerate(analysis["ranked_causes"][:5], 1):
            bar = "█" * int(info["total_score"] * 20)
            print(f"    {i}. [{info['category']:15s}] {cause}")
            print(f"       Confidence: {bar} ({info['total_score']:.2f})")
            print(f"       Supported by: {', '.join(info['supporting_symptoms'])}")

        # Collect diagnostic questions
        all_questions = set()
        for sym in scenario["symptoms"]:
            if sym in SYMPTOM_MAP:
                for q in SYMPTOM_MAP[sym]["diagnostic_questions"]:
                    all_questions.add(q)

        print()
        print("  DIAGNOSTIC QUESTIONS TO ASK:")
        for q in list(all_questions)[:6]:
            print(f"    ❓ {q}")
        print()

        all_results.append({
            "scenario": scenario["name"],
            "symptoms": scenario["symptoms"],
            "top_causes": [
                {"cause": cause, **info}
                for cause, info in analysis["ranked_causes"][:5]
            ],
        })

    print("=" * 60)
    print("HOW TO USE THIS IN PRACTICE")
    print("=" * 60)
    print("""
1. OBSERVE symptoms in your monitoring dashboards
2. MAP symptoms to this taxonomy
3. RANK probable causes by combined confidence
4. ASK diagnostic questions to narrow down
5. FIX the highest-confidence cause first
6. RE-EVALUATE — did fixing it resolve ALL symptoms?

The most common mistake: fixing the symptom instead of the root cause.
If you fix "high latency" by adding caching but the root cause is
"agent loop without limit," the problem will return worse.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/root_cause_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results/root_cause_results.json")


if __name__ == "__main__":
    demonstrate_root_cause_analyzer()
