"""
Unified Memory: Combining All Memory Types

WHY THIS EXISTS:
Real agents need multiple memory types working together.
This module shows how to combine them into a coherent system.

MEMORY TYPES:
- Short-term: Current conversation with summarization
- Long-term: Persistent facts via vector search
- Episodic: Past interactions and experiences
- Working: Current task state

RUN THIS:
    python3 unified_memory.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- All memory types working together
- Seamless context assembly
- Agent that truly "remembers"
"""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))

from llm.ollama_client import OllamaClient
import numpy as np
import os
from dotenv import load_dotenv
from typing import List, Dict, Optional, Tuple
import json
from datetime import datetime

load_dotenv()

# Import sentence transformers if available
try:
    from sentence_transformers import SentenceTransformer
    HAVE_EMBEDDINGS = True
except ImportError:
    HAVE_EMBEDDINGS = False


class UnifiedMemory:
    """
    A complete memory system combining all memory types.

    Architecture:
    ┌─────────────────────────────────────────────────────────────┐
    │                     UNIFIED MEMORY                          │
    ├──────────────────┬──────────────────┬──────────────────────┤
    │   SHORT-TERM     │    LONG-TERM     │      EPISODIC        │
    │   (Conversation) │    (Facts)       │    (Experiences)     │
    ├──────────────────┼──────────────────┼──────────────────────┤
    │ - Summary        │ - Vector store   │ - Interaction logs   │
    │ - Recent msgs    │ - Semantic search│ - Task outcomes      │
    │ - Token bounded  │ - Persistent     │ - Learnings          │
    └──────────────────┴──────────────────┴──────────────────────┘
                              │
                              ▼
                    ┌─────────────────┐
                    │  WORKING MEMORY │
                    │  (Assembled     │
                    │   Context)      │
                    └─────────────────┘
    """

    def __init__(self, client: OllamaClient):
        self.client = client

        # Embedding model
        if HAVE_EMBEDDINGS:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.embedder = None

        # Short-term memory
        self.conversation_summary: Optional[str] = None
        self.recent_messages: List[Dict] = []
        self.max_recent_messages = 10

        # Long-term memory
        self.facts: List[str] = []
        self.fact_embeddings: List[np.ndarray] = []

        # Episodic memory
        self.episodes: List[Dict] = []

        # Working memory (current task state)
        self.current_task: Optional[str] = None
        self.task_context: Dict = {}

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts into vectors."""
        if self.embedder:
            return self.embedder.encode(texts)
        else:
            np.random.seed(hash(str(texts)) % 2**32)
            return np.random.randn(len(texts), 384).astype(np.float32)

    # ==================== SHORT-TERM MEMORY ====================

    def add_message(self, role: str, content: str):
        """Add a message to short-term memory."""
        self.recent_messages.append({"role": role, "content": content})

        # Summarize if too long
        if len(self.recent_messages) > self.max_recent_messages * 2:
            self._summarize_conversation()

    def _summarize_conversation(self):
        """Compress older messages into summary."""
        older = self.recent_messages[:-self.max_recent_messages]
        self.recent_messages = self.recent_messages[-self.max_recent_messages:]

        convo_text = "\n".join([f"{m['role']}: {m['content']}" for m in older])

        prompt = f"Summarize this conversation briefly, preserving key facts:\n{convo_text}"
        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=200,
            messages=[{"role": "user", "content": prompt}]
        )

        new_summary = response.content[0].text
        if self.conversation_summary:
            self.conversation_summary = f"{self.conversation_summary}\n{new_summary}"
        else:
            self.conversation_summary = new_summary

    # ==================== LONG-TERM MEMORY ====================

    def store_fact(self, fact: str):
        """Store a fact in long-term memory."""
        embedding = self._embed([fact])[0]
        self.facts.append(fact)
        self.fact_embeddings.append(embedding)

    def retrieve_facts(self, query: str, top_k: int = 3) -> List[Tuple[str, float]]:
        """Retrieve relevant facts."""
        if not self.facts:
            return []

        query_embedding = self._embed([query])[0]
        similarities = []

        for i, fact_emb in enumerate(self.fact_embeddings):
            sim = np.dot(query_embedding, fact_emb) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(fact_emb) + 1e-8
            )
            similarities.append((self.facts[i], float(sim)))

        similarities.sort(key=lambda x: x[1], reverse=True)
        return similarities[:top_k]

    # ==================== EPISODIC MEMORY ====================

    def record_episode(self, event_type: str, details: Dict):
        """Record an episode/experience."""
        self.episodes.append({
            "type": event_type,
            "details": details,
            "timestamp": datetime.now().isoformat()
        })

    def get_relevant_episodes(self, context: str, max_episodes: int = 3) -> List[Dict]:
        """Get episodes relevant to current context."""
        # Simple recency-based retrieval (could be enhanced with embedding search)
        return self.episodes[-max_episodes:]

    # ==================== WORKING MEMORY ====================

    def set_task(self, task: str, context: Dict = None):
        """Set the current task."""
        self.current_task = task
        self.task_context = context or {}

    def update_task_context(self, key: str, value):
        """Update working memory with task-related info."""
        self.task_context[key] = value

    def clear_task(self):
        """Clear current task (task completed)."""
        self.current_task = None
        self.task_context = {}

    # ==================== CONTEXT ASSEMBLY ====================

    def assemble_context(self, query: str) -> str:
        """
        Assemble full context from all memory types.

        This is the magic: combining all memories into a coherent prompt.
        """
        context_parts = []

        # 1. Long-term facts (most persistent)
        relevant_facts = self.retrieve_facts(query, top_k=3)
        if relevant_facts:
            facts_text = "Things I know about you:\n"
            for fact, score in relevant_facts:
                facts_text += f"- {fact}\n"
            context_parts.append(facts_text)

        # 2. Episodic memories (past experiences)
        relevant_episodes = self.get_relevant_episodes(query)
        if relevant_episodes:
            episodes_text = "Recent experiences:\n"
            for ep in relevant_episodes:
                episodes_text += f"- {ep['type']}: {ep['details']}\n"
            context_parts.append(episodes_text)

        # 3. Conversation summary (compressed history)
        if self.conversation_summary:
            context_parts.append(f"Earlier in our conversation:\n{self.conversation_summary}")

        # 4. Current task (working memory)
        if self.current_task:
            task_text = f"Current task: {self.current_task}\n"
            if self.task_context:
                task_text += f"Task context: {json.dumps(self.task_context, indent=2)}"
            context_parts.append(task_text)

        return "\n\n".join(context_parts)

    def get_messages_for_llm(self, query: str) -> Tuple[str, List[Dict]]:
        """
        Get system prompt and messages for LLM call.
        """
        context = self.assemble_context(query)

        system_prompt = f"""You are a helpful assistant with comprehensive memory.

{context}

Use this context naturally in your responses. Reference remembered facts when relevant."""

        # Include recent messages
        messages = list(self.recent_messages)

        return system_prompt, messages


class UnifiedMemoryAgent:
    """
    An agent using the unified memory system.
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.memory = UnifiedMemory(client)

    def chat(self, user_message: str) -> str:
        """Chat with unified memory."""
        self.memory.add_message("user", user_message)

        # Get context
        system_prompt, messages = self.memory.get_messages_for_llm(user_message)

        # Add current message if not already there
        if not messages or messages[-1]["content"] != user_message:
            messages.append({"role": "user", "content": user_message})

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            system=system_prompt,
            messages=messages
        )

        assistant_message = response.content[0].text
        self.memory.add_message("assistant", assistant_message)

        # Extract and store facts
        self._extract_and_store_facts(user_message, assistant_message)

        return assistant_message

    def _extract_and_store_facts(self, user_msg: str, assistant_msg: str):
        """Extract facts from conversation and store them."""
        # Simple extraction: look for user statements
        if any(phrase in user_msg.lower() for phrase in ["my name is", "i am", "i have", "i work", "i live", "my birthday"]):
            self.memory.store_fact(f"User said: {user_msg}")

    def start_task(self, task: str):
        """Start a new task."""
        self.memory.set_task(task)
        self.memory.record_episode("task_started", {"task": task})

    def complete_task(self, outcome: str):
        """Complete current task."""
        self.memory.record_episode("task_completed", {
            "task": self.memory.current_task,
            "outcome": outcome
        })
        self.memory.clear_task()


def demonstrate_unified_memory():
    """
    Demonstrate all memory types working together.
    """
    print("=" * 60)
    print("UNIFIED MEMORY: All Memory Types Combined")
    print("=" * 60)
    print()

    client = OllamaClient()
    agent = UnifiedMemoryAgent(client)

    # Demonstrate each memory type
    print("DEMONSTRATION: Unified Memory in Action")
    print("-" * 50)

    # 1. Establish long-term facts
    print("\n[1] ESTABLISHING LONG-TERM FACTS")
    messages = [
        "Hi! My name is Jordan, I'm a machine learning engineer.",
        "I have a cat named Pixel who loves to sit on my keyboard.",
        "My favorite framework is PyTorch, but I also use JAX sometimes.",
    ]
    for msg in messages:
        print(f"\nYou: {msg}")
        response = agent.chat(msg)
        print(f"Agent: {response[:150]}...")

    # 2. Start a task (working memory)
    print("\n[2] STARTING A TASK (Working Memory)")
    agent.start_task("Help user build a neural network")
    agent.memory.update_task_context("framework", "PyTorch")
    agent.memory.update_task_context("problem_type", "classification")
    print(f"Current task: {agent.memory.current_task}")
    print(f"Task context: {agent.memory.task_context}")

    msg = "Can you help me build a simple neural network?"
    print(f"\nYou: {msg}")
    response = agent.chat(msg)
    print(f"Agent: {response[:200]}...")

    # 3. Fill conversation (trigger summarization)
    print("\n[3] FILLING CONVERSATION (Testing Summarization)")
    filler_messages = [
        "What layers should I use?",
        "How about the loss function?",
        "What optimizer do you recommend?",
        "How many epochs should I train for?",
        "Should I use a validation set?",
    ]
    for msg in filler_messages:
        response = agent.chat(msg)

    print(f"Conversation summary created: {agent.memory.conversation_summary is not None}")

    # 4. Test memory recall
    print("\n[4] TESTING MEMORY RECALL")

    test_questions = [
        "What's my name again?",
        "What pet do I have?",
        "What framework did we decide to use?",
    ]

    for question in test_questions:
        print(f"\nYou: {question}")
        response = agent.chat(question)
        print(f"Agent: {response}")

    # Show final memory state
    print()
    print("=" * 60)
    print("FINAL MEMORY STATE")
    print("-" * 50)

    print(f"\nLong-term facts ({len(agent.memory.facts)}):")
    for fact in agent.memory.facts[:5]:
        print(f"  - {fact[:60]}...")

    print(f"\nEpisodes ({len(agent.memory.episodes)}):")
    for ep in agent.memory.episodes[-3:]:
        print(f"  - {ep['type']}: {ep['details']}")

    print(f"\nConversation summary: {agent.memory.conversation_summary is not None}")
    print(f"Recent messages: {len(agent.memory.recent_messages)}")
    print(f"Current task: {agent.memory.current_task}")

    # Complete task
    agent.complete_task("Successfully helped user understand neural network basics")

    print()
    print("=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)
    print("""
WHAT WE DEMONSTRATED:

1. LONG-TERM MEMORY
   - Facts extracted from conversation
   - Retrieved semantically when relevant
   - Persists across conversation turns

2. SHORT-TERM MEMORY
   - Recent messages kept verbatim
   - Older messages summarized
   - Token budget maintained

3. EPISODIC MEMORY
   - Task started/completed recorded
   - Experiences logged with timestamps
   - Can inform future interactions

4. WORKING MEMORY
   - Current task tracked
   - Task context maintained
   - Cleared when task completes

THE UNIFIED APPROACH:
All memories assembled into coherent context for each LLM call.
Agent has comprehensive awareness of:
- Who the user is (long-term)
- What was just discussed (short-term)
- What happened before (episodic)
- What we're working on (working)

This is how production agents remember.
""")


def show_architecture():
    """Show architecture without running demo."""
    print()
    print("=" * 60)
    print("UNIFIED MEMORY ARCHITECTURE")
    print("=" * 60)
    print("""
┌─────────────────────────────────────────────────────────────────────┐
│                        UNIFIED MEMORY SYSTEM                        │
├─────────────────────────────────────────────────────────────────────┤
│                                                                     │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────────┐ │
│  │  SHORT-TERM     │  │   LONG-TERM     │  │     EPISODIC        │ │
│  │  MEMORY         │  │   MEMORY        │  │     MEMORY          │ │
│  ├─────────────────┤  ├─────────────────┤  ├─────────────────────┤ │
│  │ • Summary of    │  │ • Vector DB     │  │ • Task outcomes     │ │
│  │   old messages  │  │ • User facts    │  │ • Interaction logs  │ │
│  │ • Recent msgs   │  │ • Preferences   │  │ • Learning events   │ │
│  │ • Token bounded │  │ • Persistent    │  │ • Timestamps        │ │
│  └────────┬────────┘  └────────┬────────┘  └──────────┬──────────┘ │
│           │                    │                       │           │
│           └────────────────────┼───────────────────────┘           │
│                                │                                    │
│                    ┌───────────▼───────────┐                       │
│                    │    WORKING MEMORY     │                       │
│                    │    (Context Assembly) │                       │
│                    └───────────┬───────────┘                       │
│                                │                                    │
│                    ┌───────────▼───────────┐                       │
│                    │     SYSTEM PROMPT     │                       │
│                    │  + Recent Messages    │                       │
│                    └───────────┬───────────┘                       │
│                                │                                    │
│                    ┌───────────▼───────────┐                       │
│                    │         LLM           │                       │
│                    └───────────────────────┘                       │
│                                                                     │
└─────────────────────────────────────────────────────────────────────┘

CONTEXT ASSEMBLY PROCESS:

1. User sends message
2. Retrieve relevant long-term facts (semantic search)
3. Get recent episodic memories
4. Include conversation summary (if exists)
5. Add current task context (working memory)
6. Combine into system prompt
7. Send to LLM with recent messages
8. Extract new facts from response
9. Update memories accordingly
""")


if __name__ == "__main__":
    demonstrate_unified_memory()
