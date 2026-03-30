"""
Sliding Window: A Simple (But Flawed) Solution

WHY THIS EXISTS:
Sliding window is the simplest approach to managing context limits.
Keep the last N messages, drop everything else.

WHAT YOU'LL SEE:
- Predictable behavior (always keeps recent messages)
- But... important early information still gets lost
- Trade-off between window size and responsiveness

RUN THIS:
    python3 sliding_window.py

OBSERVE:
- Recent messages are always preserved
- But early instructions/context get dropped
- This is better than naive, but still limited
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
from dotenv import load_dotenv
from typing import List, Dict
import json

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

class SlidingWindowConversation:
    """
    A conversation that keeps only the last N messages.

    Pros: Never exceeds context limit
    Cons: Loses all early information
    """

    def __init__(
        self,
        client: OllamaClient,
        window_size: int = 10,
        max_tokens: int = 500
    ):
        self.client = client
        self.window_size = window_size  # Max message pairs to keep
        self.max_tokens = max_tokens
        self.messages: List[Dict] = []
        self.system_prompt = """You are a helpful assistant.
Respond concisely. If asked about something you don't have context for,
say so honestly."""

        # Track what we've dropped for analysis
        self.dropped_messages: List[Dict] = []

    def chat(self, user_message: str) -> str:
        """Send a message and get a response."""
        self.messages.append({"role": "user", "content": user_message})

        # Apply sliding window
        self._apply_window()

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=self.messages
        )

        assistant_message = response.content[0].text
        self.messages.append({"role": "assistant", "content": assistant_message})

        return assistant_message

    def _apply_window(self):
        """Keep only the last window_size message pairs."""
        max_messages = self.window_size * 2  # User + assistant pairs

        if len(self.messages) > max_messages:
            # Track what we're dropping
            dropped = self.messages[:len(self.messages) - max_messages]
            self.dropped_messages.extend(dropped)

            # Keep only recent messages
            self.messages = self.messages[-max_messages:]

    def get_stats(self) -> Dict:
        """Get conversation statistics."""
        return {
            "active_messages": len(self.messages),
            "dropped_messages": len(self.dropped_messages),
            "window_size": self.window_size
        }


def demonstrate_sliding_window():
    """
    Show how sliding window manages context.
    """
    print("=" * 60)
    print("SLIDING WINDOW: Simple Context Management")
    print("=" * 60)
    print()

    client = get_client()

    # Test with different window sizes
    window_sizes = [3, 5, 10]

    for window_size in window_sizes:
        print(f"\n{'='*60}")
        print(f"TESTING WINDOW SIZE: {window_size} message pairs")
        print("=" * 60)

        convo = SlidingWindowConversation(client, window_size=window_size)

        # Phase 1: Establish an important fact early
        print("\n[Step 1] Establishing important fact...")
        response = convo.chat("Remember this: My secret password is 'blue-elephant-42'. This is very important.")
        print(f"User: My secret password is 'blue-elephant-42'")
        print(f"Assistant: {response[:150]}...")

        # Phase 2: Have several other conversations
        print(f"\n[Step 2] Having {window_size + 3} other conversations...")
        filler_messages = [
            "What's 2 + 2?",
            "Name a color.",
            "What's the capital of Japan?",
            "How do you make coffee?",
            "What's the largest planet?",
            "Name a fruit.",
            "What's 10 * 5?",
            "Tell me a fun fact.",
            "What's the speed of light?",
            "Name a programming language.",
            "What's the boiling point of water?",
            "Name an ocean.",
            "What year did WW2 end?",
        ]

        for i, msg in enumerate(filler_messages[:window_size + 3]):
            response = convo.chat(msg)
            stats = convo.get_stats()
            print(f"  [{i+1}] Active: {stats['active_messages']}, Dropped: {stats['dropped_messages']}")

        # Phase 3: Try to recall the password
        print("\n[Step 3] Attempting to recall the password...")
        response = convo.chat("What is my secret password that I told you earlier?")
        print(f"Question: What is my secret password?")
        print(f"Response: {response}")

        # Check if password was remembered
        remembered = "blue-elephant-42" in response.lower() or "blue elephant" in response.lower()
        print(f"\nPassword remembered: {'✅ YES' if remembered else '❌ NO'}")

        stats = convo.get_stats()
        print(f"Final stats: {stats}")

    # Analysis
    print("\n" + "=" * 60)
    print("ANALYSIS: Sliding Window Trade-offs")
    print("=" * 60)
    print("""
WHAT WE OBSERVED:

┌─────────────┬────────────────┬─────────────────┐
│ Window Size │ Memory Cost    │ Early Info Lost │
├─────────────┼────────────────┼─────────────────┤
│ Small (3)   │ Low tokens     │ Very quickly    │
│ Medium (5)  │ Moderate       │ After ~5 turns  │
│ Large (10)  │ High tokens    │ After ~10 turns │
└─────────────┴────────────────┴─────────────────┘

THE FUNDAMENTAL PROBLEM:
- Sliding window is FIFO (First In, First Out)
- It has NO concept of importance
- Critical early instructions are treated same as chit-chat

BETTER APPROACHES (covered later):
1. Summarization - Compress old messages into summaries
2. Importance scoring - Keep important messages longer
3. Hybrid - Summary + recent window + retrieved facts

THE KEY INSIGHT:
"Not all messages are equal. Some should persist forever,
others can be safely forgotten."

→ Next: See results/forgetting_demo.md for visualizations
→ Then: Move to 02-embeddings/ to learn how to represent meaning
""")

    # Save analysis
    with open("results/sliding_window_analysis.json", "w") as f:
        json.dump({
            "window_sizes_tested": window_sizes,
            "conclusion": "Sliding window is simple but loses important early context",
            "recommendation": "Use hybrid approach with summarization + importance scoring"
        }, f, indent=2)

    print("\nResults saved to results/sliding_window_analysis.json")


def compare_window_strategies():
    """
    Side-by-side comparison of different window strategies.
    """
    print("\n" + "=" * 60)
    print("COMPARISON: Different Window Strategies")
    print("=" * 60)
    print("""
┌────────────────────┬──────────────────────────────────────────┐
│ Strategy           │ Behavior                                 │
├────────────────────┼──────────────────────────────────────────┤
│ No Window          │ Keep everything → eventually crashes     │
│ (naive)            │                                          │
├────────────────────┼──────────────────────────────────────────┤
│ Fixed Window       │ Keep last N → predictable but forgetful  │
│ (this module)      │                                          │
├────────────────────┼──────────────────────────────────────────┤
│ Token Budget       │ Keep messages until token limit          │
│                    │ → more precise but same forgetting issue │
├────────────────────┼──────────────────────────────────────────┤
│ Summarize + Window │ Summarize old, keep recent               │
│ (Phase 2 Module 4) │ → preserves essence, loses details       │
├────────────────────┼──────────────────────────────────────────┤
│ RAG + Window       │ Embed all, retrieve relevant             │
│ (Phase 2 Module 3) │ → best of both worlds                    │
└────────────────────┴──────────────────────────────────────────┘

RECOMMENDATION FOR AGENTS:
1. Always keep system prompt (never drop)
2. Summarize conversation periodically
3. Store important facts in vector store
4. Keep recent window for immediate context
5. Retrieve relevant history on demand
""")


if __name__ == "__main__":
    demonstrate_sliding_window()
    compare_window_strategies()