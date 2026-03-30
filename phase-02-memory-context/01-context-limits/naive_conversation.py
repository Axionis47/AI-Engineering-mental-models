"""
Naive Conversation: Watch Memory Overflow in Action

WHY THIS EXISTS:
This demonstrates the fundamental problem with LLMs — they have a
limited context window and will lose information when it overflows.

WHAT YOU'LL SEE:
- A conversation that works fine at first
- Information given early gets "forgotten"
- The model contradicts itself or loses track

RUN THIS:
    python3 naive_conversation.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Early messages get dropped when context fills up
- The model "forgets" things you told it
- This is why real agents need memory systems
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

class NaiveConversation:
    """
    A conversation that keeps ALL history.

    This will eventually break when context window overflows.
    """

    def __init__(self, client: OllamaClient, max_tokens: int = 1000):
        self.client = client
        self.max_tokens = max_tokens
        self.messages: List[Dict] = []
        self.system_prompt = """You are a helpful assistant with perfect memory.
You remember everything the user tells you and can recall it accurately.
Always acknowledge what you remember about the user."""

    def chat(self, user_message: str) -> str:
        """Send a message and get a response."""
        self.messages.append({"role": "user", "content": user_message})

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=self.messages
        )

        assistant_message = response.content[0].text
        self.messages.append({"role": "assistant", "content": assistant_message})

        return assistant_message

    def get_token_estimate(self) -> int:
        """Rough estimate of tokens used (4 chars ≈ 1 token)."""
        total_chars = len(self.system_prompt)
        for msg in self.messages:
            total_chars += len(msg["content"])
        return total_chars // 4

    def get_message_count(self) -> int:
        """Number of messages in history."""
        return len(self.messages)


def demonstrate_context_limits():
    """
    Show how context limits cause information loss.
    """
    print("=" * 60)
    print("NAIVE CONVERSATION: Watch Memory Overflow")
    print("=" * 60)
    print()

    client = get_client()
    convo = NaiveConversation(client)

    # Phase 1: Establish important facts
    print("PHASE 1: Establishing Important Facts")
    print("-" * 40)

    important_facts = [
        "My name is Alex and I'm a software engineer.",
        "I have a dog named Max who is a golden retriever.",
        "My favorite programming language is Python.",
        "I was born on March 15, 1990.",
        "My secret code word is 'pineapple'.",
    ]

    for fact in important_facts:
        print(f"\nUser: {fact}")
        response = convo.chat(fact)
        print(f"Assistant: {response[:200]}...")
        print(f"[Tokens: ~{convo.get_token_estimate()}, Messages: {convo.get_message_count()}]")

    # Phase 2: Fill context with other conversation
    print("\n" + "=" * 60)
    print("PHASE 2: Filling Context with Other Topics")
    print("-" * 40)
    print("(Adding many messages to push early facts out of context)")
    print()

    filler_topics = [
        "Tell me about the history of Python programming language.",
        "What are the best practices for writing clean code?",
        "Explain the difference between REST and GraphQL APIs.",
        "What is containerization and why use Docker?",
        "How does machine learning differ from traditional programming?",
        "What are microservices and when should you use them?",
        "Explain the concept of CI/CD pipelines.",
        "What is the CAP theorem in distributed systems?",
        "How does garbage collection work in modern languages?",
        "What are the principles of functional programming?",
    ]

    for i, topic in enumerate(filler_topics):
        response = convo.chat(topic)
        print(f"[{i+1}] Topic: {topic[:40]}...")
        print(f"    Tokens: ~{convo.get_token_estimate()}, Messages: {convo.get_message_count()}")

    # Phase 3: Test recall of early facts
    print("\n" + "=" * 60)
    print("PHASE 3: Testing Recall of Early Facts")
    print("-" * 40)
    print("(Can the model still remember what we told it?)")
    print()

    recall_questions = [
        ("What is my name?", "Alex"),
        ("What kind of pet do I have and what's its name?", "dog named Max, golden retriever"),
        ("What's my favorite programming language?", "Python"),
        ("When was I born?", "March 15, 1990"),
        ("What is my secret code word?", "pineapple"),
    ]

    results = []
    for question, expected in recall_questions:
        print(f"\nQuestion: {question}")
        print(f"Expected: {expected}")
        response = convo.chat(question)
        print(f"Response: {response[:300]}")

        # Simple check if expected content appears in response
        recalled = expected.lower() in response.lower()
        results.append({
            "question": question,
            "expected": expected,
            "response": response,
            "recalled": recalled
        })
        print(f"Recalled correctly: {'✅' if recalled else '❌'}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY: What Happened?")
    print("=" * 60)

    recalled_count = sum(1 for r in results if r["recalled"])
    total = len(results)

    print(f"""
Results: {recalled_count}/{total} facts recalled correctly

WHAT WE OBSERVED:
- Early facts may be forgotten as context fills up
- The model has no persistent memory between "sessions"
- Important information gets pushed out by newer messages

WHY THIS HAPPENS:
- Context window has a fixed token limit
- When full, oldest messages are typically truncated
- No automatic summarization or prioritization

THE SOLUTION:
This is why we need proper memory systems:
1. Summarization - Compress old conversations
2. Vector stores - Store and retrieve relevant facts
3. Episodic memory - Remember important interactions

→ Next: Run sliding_window.py to see a basic mitigation strategy
""")

    # Save results
    with open("results/naive_conversation_results.json", "w") as f:
        json.dump({
            "final_token_estimate": convo.get_token_estimate(),
            "final_message_count": convo.get_message_count(),
            "recall_results": results,
            "recall_rate": recalled_count / total
        }, f, indent=2)

    print("Results saved to results/naive_conversation_results.json")


if __name__ == "__main__":
    demonstrate_context_limits()