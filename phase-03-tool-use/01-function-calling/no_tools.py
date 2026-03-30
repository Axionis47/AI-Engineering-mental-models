"""
No Tools: Watch the LLM Hallucinate

WHY THIS EXISTS:
This demonstrates the fundamental limitation of LLMs without tools.
They can only generate text based on training data — they can't
access real-time information or perform actual computations.

WHAT YOU'LL SEE:
- Math errors (LLMs guess at calculations)
- Outdated information (training data has a cutoff)
- Confident but wrong answers (hallucination)

RUN THIS:
    python3 no_tools.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- The model sounds confident but is often wrong
- It has no way to verify its answers
- This is why tools are essential for reliable agents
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

def ask_without_tools(client: OllamaClient, question: str) -> str:
    """Ask a question without any tools."""
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=500,
        messages=[{
            "role": "user",
            "content": f"{question}\n\nProvide a direct answer. Be specific with numbers if applicable."
        }]
    )
    return response.content[0].text


def demonstrate_no_tools():
    """
    Show what happens when LLMs answer without tools.
    """
    print("=" * 60)
    print("NO TOOLS: Watching the LLM Work Without Grounding")
    print("=" * 60)
    print()

    client = get_client()

    # Test cases that expose limitations
    test_cases = [
        # Math - LLMs often get complex calculations wrong
        {
            "category": "Mathematics",
            "question": "What is 2847 × 3912?",
            "actual_answer": 2847 * 3912,
            "why_fails": "LLMs don't compute; they pattern-match from training"
        },
        {
            "category": "Mathematics",
            "question": "What is the square root of 7921?",
            "actual_answer": 89,  # 89 * 89 = 7921
            "why_fails": "No actual calculation capability"
        },
        # Real-time information - Impossible without tools
        {
            "category": "Real-time Data",
            "question": "What is the current temperature in Tokyo right now?",
            "actual_answer": "Requires API call",
            "why_fails": "Training data is static; can't access current weather"
        },
        {
            "category": "Real-time Data",
            "question": f"What day of the week is it today ({datetime.now().strftime('%Y-%m-%d')})?",
            "actual_answer": datetime.now().strftime('%A'),
            "why_fails": "May not know current date in real-time"
        },
        # Knowledge cutoff
        {
            "category": "Current Events",
            "question": "What is the current stock price of Apple (AAPL)?",
            "actual_answer": "Changes every second",
            "why_fails": "Stock prices require real-time API"
        },
        # Computations that need precision
        {
            "category": "Complex Calculation",
            "question": "If I invest $10,000 at 7.5% annual interest compounded monthly, how much will I have after 5 years?",
            "actual_answer": round(10000 * (1 + 0.075/12)**(12*5), 2),  # ~$14,536.99
            "why_fails": "Complex compound interest calculation"
        },
    ]

    results = []

    for test in test_cases:
        print(f"\n{'='*60}")
        print(f"Category: {test['category']}")
        print(f"Question: {test['question']}")
        print("-" * 40)

        response = ask_without_tools(client, test["question"])

        print(f"LLM Answer: {response[:300]}{'...' if len(response) > 300 else ''}")
        print(f"\nActual Answer: {test['actual_answer']}")
        print(f"Why this fails: {test['why_fails']}")

        results.append({
            "category": test["category"],
            "question": test["question"],
            "llm_answer": response,
            "actual_answer": str(test["actual_answer"]),
            "limitation": test["why_fails"]
        })

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: Why Tools Are Essential")
    print("=" * 60)
    print("""
WHAT WE OBSERVED:

1. MATHEMATICS
   - LLMs don't calculate; they predict likely-looking numbers
   - Complex calculations are often wrong
   - No way to verify correctness

2. REAL-TIME INFORMATION
   - Training data has a cutoff date
   - Cannot access current weather, stocks, news
   - Any "current" data is fabricated

3. HALLUCINATION CONFIDENCE
   - Wrong answers are stated confidently
   - No uncertainty expressed
   - User has no way to know it's wrong

THE CORE PROBLEM:
LLMs are trained to produce plausible text, not correct answers.
Without tools, they have no way to:
- Perform actual calculations
- Access current data
- Verify their responses

THE SOLUTION:
Tools provide GROUNDING:
- Calculator tool → actual math
- Weather API → real temperature
- Search tool → current information

→ Next: Run with_tools.py to see the difference
""")

    # Save results
    with open("results/no_tools_results.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/no_tools_results.json")


if __name__ == "__main__":
    demonstrate_no_tools()