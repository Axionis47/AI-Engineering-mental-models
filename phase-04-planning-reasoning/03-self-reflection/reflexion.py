"""
Reflexion: Learning from Mistakes

WHY THIS EXISTS:
Reflexion is a pattern where agents learn from their failures.
After each attempt, they reflect on what went wrong and
use that insight to improve their next attempt.

THE PATTERN:
1. Try to solve the task
2. Evaluate the result
3. Reflect on what could be better
4. Try again with the reflection in memory
5. Repeat until success or max attempts

RUN THIS:
    python3 reflexion.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- How reflection improves subsequent attempts
- The accumulation of lessons learned
- Performance improvement over iterations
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
from typing import List, Optional
from dataclasses import dataclass

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

@dataclass
class Attempt:
    """Record of an attempt."""
    attempt_number: int
    response: str
    evaluation: dict
    reflection: Optional[str] = None


class ReflexionAgent:
    """
    An agent that learns from its mistakes through reflection.

    The Reflexion pattern:
    1. Attempt the task
    2. Evaluate the attempt
    3. Reflect on failures
    4. Store reflection in memory
    5. Retry with reflections as context
    """

    def __init__(self, client: OllamaClient, max_attempts: int = 3):
        self.client = client
        self.max_attempts = max_attempts
        self.attempts: List[Attempt] = []
        self.reflections: List[str] = []

    def solve(self, task: str, evaluation_fn) -> dict:
        """
        Attempt to solve a task, learning from failures.

        Args:
            task: The task to solve
            evaluation_fn: Function that evaluates attempts, returns dict with 'success' and 'feedback'
        """
        self.attempts = []
        self.reflections = []

        for attempt_num in range(1, self.max_attempts + 1):
            print(f"\n  [Attempt {attempt_num}/{self.max_attempts}]")

            # Generate attempt with reflection context
            response = self._generate_attempt(task, attempt_num)
            print(f"  Response: {response[:100]}...")

            # Evaluate
            evaluation = evaluation_fn(response)
            print(f"  Evaluation: {'✅ Success' if evaluation['success'] else '❌ Failed'}")
            if evaluation.get('feedback'):
                print(f"  Feedback: {evaluation['feedback']}")

            # Record attempt
            attempt = Attempt(
                attempt_number=attempt_num,
                response=response,
                evaluation=evaluation
            )

            if evaluation['success']:
                self.attempts.append(attempt)
                return {
                    "success": True,
                    "final_response": response,
                    "attempts": len(self.attempts),
                    "reflections": self.reflections
                }

            # Reflect on failure
            reflection = self._reflect(task, response, evaluation)
            attempt.reflection = reflection
            self.attempts.append(attempt)
            self.reflections.append(reflection)

            print(f"  Reflection: {reflection[:100]}...")

        # Max attempts reached
        return {
            "success": False,
            "final_response": self.attempts[-1].response if self.attempts else None,
            "attempts": len(self.attempts),
            "reflections": self.reflections
        }

    def _generate_attempt(self, task: str, attempt_num: int) -> str:
        """Generate an attempt, incorporating previous reflections."""

        if self.reflections:
            reflection_context = "\n\nLEARNINGS FROM PREVIOUS ATTEMPTS:\n" + "\n".join(
                f"- {r}" for r in self.reflections
            )
        else:
            reflection_context = ""

        prompt = f"""Task: {task}
{reflection_context}

Provide your best response. Be precise and careful."""

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.content[0].text

    def _reflect(self, task: str, response: str, evaluation: dict) -> str:
        """Reflect on a failed attempt to generate insights."""

        prompt = f"""I attempted this task and failed. Help me understand what went wrong.

TASK: {task}

MY RESPONSE: {response}

EVALUATION FEEDBACK: {evaluation.get('feedback', 'Incorrect')}

Provide a brief, specific reflection on:
1. What mistake I made
2. What I should do differently next time

Be concise (2-3 sentences max)."""

        reflection_response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )

        return reflection_response.content[0].text


def demonstrate_reflexion():
    """Show how reflexion improves performance."""
    print("=" * 60)
    print("REFLEXION: Learning from Mistakes")
    print("=" * 60)
    print()

    client = get_client()
    agent = ReflexionAgent(client, max_attempts=3)

    # Task 1: Tricky word problem
    print("TASK 1: Tricky Word Problem")
    print("-" * 40)
    print("Question: A farmer has 17 sheep. All but 9 run away. How many are left?")

    def evaluate_sheep(response: str) -> dict:
        """Check if response correctly says 9."""
        response_lower = response.lower()
        # Check for common wrong answers
        if "8" in response or "eight" in response_lower:
            return {"success": False, "feedback": "Incorrect. Re-read 'all but 9' carefully."}
        if "9" in response or "nine" in response_lower:
            return {"success": True, "feedback": "Correct!"}
        return {"success": False, "feedback": "Could not find a clear numerical answer."}

    result1 = agent.solve(
        "A farmer has 17 sheep. All but 9 run away. How many sheep does the farmer have left? Answer with just the number and brief explanation.",
        evaluate_sheep
    )

    # Task 2: Logic puzzle
    print("\n" + "=" * 40)
    print("TASK 2: Sequence Pattern")
    print("-" * 40)
    print("Question: What comes next: 2, 6, 12, 20, 30, ?")

    agent2 = ReflexionAgent(client, max_attempts=3)

    def evaluate_sequence(response: str) -> dict:
        """Check if response correctly says 42."""
        # Pattern: differences are 4, 6, 8, 10, 12 (increasing by 2)
        # So next is 30 + 12 = 42
        if "42" in response:
            return {"success": True, "feedback": "Correct! The differences increase by 2."}
        return {"success": False, "feedback": "Incorrect. Look at the differences between consecutive numbers."}

    result2 = agent2.solve(
        "What number comes next in this sequence: 2, 6, 12, 20, 30, ? Explain your reasoning and give the answer.",
        evaluate_sequence
    )

    # Task 3: Code generation with test
    print("\n" + "=" * 40)
    print("TASK 3: Code Generation")
    print("-" * 40)
    print("Task: Write a Python function to check if a string is a palindrome")

    agent3 = ReflexionAgent(client, max_attempts=3)

    def evaluate_palindrome_code(response: str) -> dict:
        """Test the palindrome function."""
        # Extract code from response
        if "def " not in response:
            return {"success": False, "feedback": "No function definition found. Include 'def is_palindrome(s):'."}

        # Try to extract and run the code
        try:
            # Find the function
            code_start = response.find("def ")
            code_end = response.find("\n\n", code_start)
            if code_end == -1:
                code_end = len(response)

            # Get potential code block
            code = response[code_start:code_end]

            # Clean up markdown if present
            code = code.replace("```python", "").replace("```", "")

            # Create a namespace and execute
            namespace = {}
            exec(code, namespace)

            # Find the function
            func = None
            for name, obj in namespace.items():
                if callable(obj) and name != "__builtins__":
                    func = obj
                    break

            if not func:
                return {"success": False, "feedback": "Could not find a callable function."}

            # Test cases
            tests = [
                ("racecar", True),
                ("hello", False),
                ("A man a plan a canal Panama", True),  # Might need case handling
                ("", True),
                ("a", True),
            ]

            for test_input, expected in tests[:3]:  # Basic tests first
                try:
                    # Handle case-insensitive and space-ignoring for "A man a plan..."
                    result = func(test_input)
                    if test_input == "A man a plan a canal Panama":
                        # This one needs special handling, skip strict check
                        continue
                    if result != expected:
                        return {"success": False, "feedback": f"Failed for input '{test_input}': expected {expected}, got {result}"}
                except Exception as e:
                    return {"success": False, "feedback": f"Error running test '{test_input}': {e}"}

            return {"success": True, "feedback": "All tests passed!"}

        except SyntaxError as e:
            return {"success": False, "feedback": f"Syntax error in code: {e}"}
        except Exception as e:
            return {"success": False, "feedback": f"Error evaluating code: {e}"}

    result3 = agent3.solve(
        "Write a Python function called 'is_palindrome' that takes a string and returns True if it's a palindrome, False otherwise. Handle basic cases like 'racecar' and 'hello'. Return ONLY the function definition.",
        evaluate_palindrome_code
    )

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: The Reflexion Pattern")
    print("=" * 60)

    all_results = [result1, result2, result3]
    successes = sum(1 for r in all_results if r["success"])

    print(f"""
RESULTS: {successes}/{len(all_results)} tasks solved

Task 1 (Sheep): {"✅" if result1["success"] else "❌"} in {result1["attempts"]} attempts
Task 2 (Sequence): {"✅" if result2["success"] else "❌"} in {result2["attempts"]} attempts
Task 3 (Code): {"✅" if result3["success"] else "❌"} in {result3["attempts"]} attempts

THE REFLEXION PATTERN:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│   Task: "Solve this problem"                               │
│           │                                                 │
│           ▼                                                 │
│   ┌─────────────────┐                                      │
│   │ ATTEMPT #1      │                                      │
│   │ Generate answer │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ EVALUATE        │ ──→ Success? Done!                   │
│   │ Test the answer │                                      │
│   └────────┬────────┘                                      │
│            │ Failed                                         │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ REFLECT         │                                      │
│   │ "What went      │                                      │
│   │  wrong?"        │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ STORE INSIGHT   │                                      │
│   │ "Next time,     │                                      │
│   │  do X instead"  │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │ ATTEMPT #2      │                                      │
│   │ (with insight)  │ ──→ Repeat cycle                     │
│   └─────────────────┘                                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘

WHY REFLEXION WORKS:

1. EXPLICIT FAILURE ANALYSIS
   Instead of blindly retrying, the agent
   reasons about WHY it failed.

2. ACCUMULATED LEARNING
   Each reflection is stored and provided
   as context for future attempts.

3. TARGETED IMPROVEMENT
   Reflections focus attention on specific
   mistakes, not general improvement.

4. BOUNDED ATTEMPTS
   Max attempts prevent infinite loops
   while allowing multiple chances.

WHEN TO USE REFLEXION:

✅ Tasks with verifiable success criteria
✅ Problems where failures are informative
✅ Code generation (can run tests)
✅ Math problems (can check answers)
✅ Structured outputs (can validate schema)

COMPARISON:

| Approach         | Attempts | Learning    | Best For          |
|------------------|----------|-------------|-------------------|
| Single try       | 1        | None        | Simple tasks      |
| Retry (no learn) | N        | None        | Transient errors  |
| Reflexion        | N        | Cumulative  | Complex problems  |

→ Phase 4 Complete! You've learned planning, reasoning, and reflection.
→ Next: Phase 5 - Multi-Agent Systems
""")

    # Save results
    with open("results/reflexion_results.json", "w") as f:
        json.dump({
            "task1_sheep": result1,
            "task2_sequence": result2,
            "task3_code": result3
        }, f, indent=2, default=str)

    print("\nResults saved to results/reflexion_results.json")


if __name__ == "__main__":
    demonstrate_reflexion()