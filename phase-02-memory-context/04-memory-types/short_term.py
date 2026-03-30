"""
Short-Term Memory: Conversation Buffer with Summarization

WHY THIS EXISTS:
Short-term memory keeps track of the current conversation.
When it gets too long, we summarize older parts to preserve context.

THE PATTERN:
- Keep last N messages verbatim
- Summarize older messages
- Always include the summary for context

RUN THIS:
    python3 short_term.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Recent messages preserved exactly
- Older context compressed into summary
- Model still "remembers" early conversation
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import os
from dotenv import load_dotenv
from typing import List, Dict, Optional
import json

load_dotenv()


class ShortTermMemory:
    """
    Conversation memory with automatic summarization.

    Structure:
    - Summary of older conversation (compressed context)
    - Recent messages (verbatim, last N turns)

    This ensures we never lose important context while
    staying within token limits.
    """

    def __init__(
        self,
        client: OllamaClient,
        recent_turns: int = 5,
        summarize_threshold: int = 10
    ):
        self.client = client
        self.recent_turns = recent_turns  # How many recent turns to keep verbatim
        self.summarize_threshold = summarize_threshold  # When to trigger summarization

        self.messages: List[Dict] = []
        self.summary: Optional[str] = None
        self.total_turns = 0

    def add_user_message(self, content: str):
        """Add a user message."""
        self.messages.append({"role": "user", "content": content})
        self._maybe_summarize()

    def add_assistant_message(self, content: str):
        """Add an assistant message."""
        self.messages.append({"role": "assistant", "content": content})
        self.total_turns += 1

    def _maybe_summarize(self):
        """Summarize older messages if we exceed threshold."""
        if len(self.messages) > self.summarize_threshold * 2:
            self._create_summary()

    def _create_summary(self):
        """Compress older messages into a summary."""
        # Keep recent messages verbatim
        recent_count = self.recent_turns * 2  # User + assistant pairs
        older_messages = self.messages[:-recent_count]
        recent_messages = self.messages[-recent_count:]

        if not older_messages:
            return

        # Create summary of older messages
        conversation_text = "\n".join([
            f"{m['role'].upper()}: {m['content']}"
            for m in older_messages
        ])

        summary_prompt = f"""Summarize the following conversation, preserving:
1. Key facts mentioned by the user (names, preferences, requirements)
2. Important decisions or conclusions reached
3. Any commitments or action items

Be concise but don't lose critical information.

CONVERSATION:
{conversation_text}

SUMMARY:"""

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=300,
            messages=[{"role": "user", "content": summary_prompt}]
        )

        new_summary = response.content[0].text

        # Combine with existing summary if any
        if self.summary:
            self.summary = f"{self.summary}\n\nMore recent: {new_summary}"
        else:
            self.summary = new_summary

        # Keep only recent messages
        self.messages = recent_messages

        print(f"[Memory] Summarized {len(older_messages)} messages")
        print(f"[Memory] Summary: {self.summary[:100]}...")

    def get_context_messages(self) -> List[Dict]:
        """
        Get messages to send to the LLM.

        Returns system message with summary + recent messages.
        """
        context_messages = []

        # Include summary as a system message or first user context
        if self.summary:
            summary_msg = {
                "role": "user",
                "content": f"[Previous conversation summary: {self.summary}]\n\nContinuing our conversation:"
            }
            context_messages.append(summary_msg)

            # Add a placeholder assistant acknowledgment
            context_messages.append({
                "role": "assistant",
                "content": "I understand. Let's continue where we left off."
            })

        # Add recent messages
        context_messages.extend(self.messages)

        return context_messages

    def get_stats(self) -> Dict:
        """Get memory statistics."""
        return {
            "total_turns": self.total_turns,
            "recent_messages": len(self.messages),
            "has_summary": self.summary is not None,
            "summary_length": len(self.summary) if self.summary else 0
        }


class ConversationWithMemory:
    """
    A conversation manager using short-term memory.
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.memory = ShortTermMemory(client, recent_turns=3, summarize_threshold=5)
        self.system_prompt = """You are a helpful assistant with excellent memory.
You remember everything from our conversation, including details from the summary
of earlier conversation if provided. Always acknowledge relevant context."""

    def chat(self, user_message: str) -> str:
        """Send a message and get a response."""
        self.memory.add_user_message(user_message)

        # Get context (summary + recent)
        messages = self.memory.get_context_messages()

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            system=self.system_prompt,
            messages=messages
        )

        assistant_message = response.content[0].text
        self.memory.add_assistant_message(assistant_message)

        return assistant_message


def demonstrate_short_term_memory():
    """
    Show how short-term memory with summarization works.
    """
    print("=" * 60)
    print("SHORT-TERM MEMORY: Conversation with Summarization")
    print("=" * 60)
    print()

    client = OllamaClient()
    convo = ConversationWithMemory(client)

    # Simulate a long conversation
    conversation_script = [
        # Establish facts
        "Hi! My name is Sarah and I'm a software engineer at TechCorp.",
        "I have two cats named Whiskers and Mittens.",
        "My favorite programming language is Rust, but I also use Python at work.",

        # More conversation to trigger summarization
        "What do you think about the future of AI?",
        "That's interesting. How about quantum computing?",
        "What programming languages do you think will be popular in 10 years?",
        "Do you have any book recommendations for someone learning about distributed systems?",
        "What about resources for learning Rust specifically?",

        # Test recall after summarization
        "Wait, do you still remember my name?",
        "And my cats' names?",
        "What about my favorite programming language?",
    ]

    print("CONVERSATION")
    print("-" * 50)

    for message in conversation_script:
        print(f"\nYou: {message}")
        response = convo.chat(message)
        print(f"Assistant: {response[:200]}{'...' if len(response) > 200 else ''}")

        stats = convo.memory.get_stats()
        print(f"\n[Stats: {stats['total_turns']} turns, {stats['recent_messages']} recent, summary: {stats['has_summary']}]")

    # Final analysis
    print()
    print("=" * 60)
    print("ANALYSIS")
    print("-" * 50)

    stats = convo.memory.get_stats()
    print(f"""
Total conversation turns: {stats['total_turns']}
Messages in memory: {stats['recent_messages']}
Has summary: {stats['has_summary']}
Summary length: {stats['summary_length']} chars

WHAT HAPPENED:
1. Early messages (name, cats, language) were captured
2. When memory filled up, older messages were summarized
3. Critical facts preserved in the summary
4. Recent messages kept verbatim for context
5. Model could still recall early facts!

KEY INSIGHT:
Short-term memory with summarization gives us:
- Unlimited conversation length
- No loss of critical facts
- Fresh context for recent turns
- Bounded token usage
""")

    # Save results
    results = {
        "conversation_length": len(conversation_script),
        "final_stats": stats,
        "summary": convo.memory.summary
    }

    with open("results/short_term_demo.json", "w") as f:
        json.dump(results, f, indent=2)

    print("\nResults saved to results/short_term_demo.json")
    print("\n→ Next: Run long_term.py to see persistent fact storage")


def show_memory_explanation():
    """Show explanation without running demo."""
    print()
    print("=" * 60)
    print("SHORT-TERM MEMORY EXPLAINED")
    print("=" * 60)
    print("""
SHORT-TERM MEMORY STRUCTURE:

┌─────────────────────────────────────────────────────────────┐
│                    SHORT-TERM MEMORY                        │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ SUMMARY (compressed older context)                   │   │
│  │ "User is Sarah, software engineer at TechCorp.      │   │
│  │  Has cats Whiskers and Mittens. Prefers Rust..."    │   │
│  └─────────────────────────────────────────────────────┘   │
│                          +                                  │
│  ┌─────────────────────────────────────────────────────┐   │
│  │ RECENT MESSAGES (verbatim, last N turns)             │   │
│  │                                                      │   │
│  │ User: "What about Rust resources?"                  │   │
│  │ Assistant: "For Rust, I recommend..."               │   │
│  │ User: "Do you remember my name?"                    │   │
│  │ ...                                                  │   │
│  └─────────────────────────────────────────────────────┘   │
│                                                             │
└─────────────────────────────────────────────────────────────┘

SUMMARIZATION TRIGGER:

Turn 1:  [msg]
Turn 2:  [msg, msg]
Turn 3:  [msg, msg, msg]
Turn 4:  [msg, msg, msg, msg]
Turn 5:  [msg, msg, msg, msg, msg]  ← Threshold reached!
         ↓
         [SUMMARY] + [msg, msg]     ← Compressed!

WHY THIS WORKS:
1. LLM reads summary first → has context
2. Then reads recent messages → has details
3. Can answer questions about any point in conversation
4. Token count stays bounded
""")


if __name__ == "__main__":
    demonstrate_short_term_memory()
