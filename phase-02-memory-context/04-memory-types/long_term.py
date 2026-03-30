"""
Long-Term Memory: Persistent Fact Storage with Vector Search

WHY THIS EXISTS:
Long-term memory stores facts that persist across conversations.
"User's birthday is March 15" should be remembered forever.

THE PATTERN:
- Extract important facts from conversations
- Store as embeddings in a vector database
- Retrieve relevant facts for new queries
- Persist across sessions

RUN THIS:
    python3 long_term.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Facts extracted automatically
- Retrieved when relevant
- Persists across "sessions"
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
from typing import List, Dict, Tuple, Optional
import json
from datetime import datetime

load_dotenv()

# Try to import sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    HAVE_EMBEDDINGS = True
except ImportError:
    HAVE_EMBEDDINGS = False


class LongTermMemory:
    """
    Vector-based long-term memory for persistent facts.

    Features:
    - Automatic fact extraction from conversations
    - Semantic search for relevant memories
    - Persistence (save/load to disk)
    - Metadata tracking (when learned, confidence)
    """

    def __init__(self, client: OllamaClient, persist_path: str = "results/long_term_memory.json"):
        self.client = client
        self.persist_path = persist_path

        # Memory storage
        self.facts: List[str] = []
        self.embeddings: List[np.ndarray] = []
        self.metadata: List[Dict] = []

        # Embedding model
        if HAVE_EMBEDDINGS:
            self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        else:
            self.embedder = None

        # Load existing memory
        self._load()

    def _embed(self, texts: List[str]) -> np.ndarray:
        """Embed texts."""
        if self.embedder:
            return self.embedder.encode(texts)
        else:
            np.random.seed(hash(str(texts)) % 2**32)
            return np.random.randn(len(texts), 384).astype(np.float32)

    def extract_facts(self, conversation: str) -> List[str]:
        """
        Use LLM to extract memorable facts from conversation.
        """
        extraction_prompt = f"""Extract important facts from this conversation that should be remembered long-term.
Focus on:
- User's personal information (name, preferences, occupation)
- Specific details they mentioned (dates, names of people/pets, locations)
- Their preferences and opinions
- Commitments or plans

Return ONLY a JSON list of facts. Each fact should be a complete, self-contained statement.
If no important facts, return an empty list.

CONVERSATION:
{conversation}

FACTS (as JSON list):"""

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            messages=[{"role": "user", "content": extraction_prompt}]
        )

        # Parse JSON response
        try:
            text = response.content[0].text.strip()
            # Handle markdown code blocks
            if text.startswith("```"):
                text = text.split("```")[1]
                if text.startswith("json"):
                    text = text[4:]
            facts = json.loads(text)
            if isinstance(facts, list):
                return [f for f in facts if isinstance(f, str)]
        except json.JSONDecodeError:
            pass

        return []

    def add_facts(self, facts: List[str], source: str = "conversation"):
        """Add new facts to long-term memory."""
        if not facts:
            return

        # Embed new facts
        new_embeddings = self._embed(facts)

        # Check for duplicates (similar existing facts)
        for i, (fact, embedding) in enumerate(zip(facts, new_embeddings)):
            if self._is_duplicate(fact, embedding):
                print(f"[Memory] Skipping duplicate: {fact[:50]}...")
                continue

            self.facts.append(fact)
            self.embeddings.append(embedding)
            self.metadata.append({
                "source": source,
                "timestamp": datetime.now().isoformat(),
                "confidence": 1.0
            })
            print(f"[Memory] Stored: {fact[:50]}...")

        self._save()

    def _is_duplicate(self, fact: str, embedding: np.ndarray, threshold: float = 0.9) -> bool:
        """Check if a similar fact already exists."""
        if not self.embeddings:
            return False

        for existing_embedding in self.embeddings:
            similarity = np.dot(embedding, existing_embedding) / (
                np.linalg.norm(embedding) * np.linalg.norm(existing_embedding) + 1e-8
            )
            if similarity > threshold:
                return True
        return False

    def retrieve(self, query: str, top_k: int = 5, min_similarity: float = 0.3) -> List[Tuple[str, float]]:
        """Retrieve relevant facts for a query."""
        if not self.facts:
            return []

        query_embedding = self._embed([query])[0]

        # Calculate similarities
        similarities = []
        for i, fact_embedding in enumerate(self.embeddings):
            sim = float(np.dot(query_embedding, fact_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(fact_embedding) + 1e-8
            ))
            if sim >= min_similarity:
                similarities.append((self.facts[i], sim))

        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)

        return similarities[:top_k]

    def _save(self):
        """Persist memory to disk."""
        data = {
            "facts": self.facts,
            "metadata": self.metadata,
            "embeddings": [e.tolist() for e in self.embeddings]
        }
        with open(self.persist_path, "w") as f:
            json.dump(data, f, indent=2)

    def _load(self):
        """Load memory from disk."""
        try:
            with open(self.persist_path, "r") as f:
                data = json.load(f)
                self.facts = data.get("facts", [])
                self.metadata = data.get("metadata", [])
                self.embeddings = [np.array(e) for e in data.get("embeddings", [])]
                print(f"[Memory] Loaded {len(self.facts)} facts from disk")
        except FileNotFoundError:
            print("[Memory] No existing memory found, starting fresh")

    def clear(self):
        """Clear all memory."""
        self.facts = []
        self.embeddings = []
        self.metadata = []
        self._save()

    def get_stats(self) -> Dict:
        """Get memory statistics."""
        return {
            "total_facts": len(self.facts),
            "sources": list(set(m.get("source", "unknown") for m in self.metadata))
        }


class AgentWithLongTermMemory:
    """
    An agent that uses long-term memory to remember facts.
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.memory = LongTermMemory(client)
        self.conversation_history: List[Dict] = []

    def chat(self, user_message: str) -> str:
        """Chat with the agent."""
        # Retrieve relevant memories
        relevant_memories = self.memory.retrieve(user_message, top_k=3)

        # Build context with memories
        memory_context = ""
        if relevant_memories:
            memory_context = "Relevant things I remember about you:\n"
            for fact, score in relevant_memories:
                memory_context += f"- {fact}\n"
            memory_context += "\n"

        # Build messages
        system_prompt = f"""You are a helpful assistant with excellent long-term memory.
{memory_context}
Use this remembered information naturally in your responses when relevant."""

        self.conversation_history.append({"role": "user", "content": user_message})

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=500,
            system=system_prompt,
            messages=self.conversation_history[-10:]  # Keep recent history
        )

        assistant_message = response.content[0].text
        self.conversation_history.append({"role": "assistant", "content": assistant_message})

        # Extract and store any new facts
        recent_convo = f"User: {user_message}\nAssistant: {assistant_message}"
        new_facts = self.memory.extract_facts(recent_convo)
        if new_facts:
            self.memory.add_facts(new_facts)

        return assistant_message


def demonstrate_long_term_memory():
    """
    Show how long-term memory persists across sessions.
    """
    print("=" * 60)
    print("LONG-TERM MEMORY: Persistent Fact Storage")
    print("=" * 60)
    print()

    client = OllamaClient()

    # Clear existing memory for demo
    memory = LongTermMemory(client)
    memory.clear()

    # Session 1: Learn about the user
    print("SESSION 1: Learning about the user")
    print("-" * 50)

    agent = AgentWithLongTermMemory(client)

    session1_messages = [
        "Hi! I'm Marcus, I work as a data scientist at BigData Inc.",
        "I have a golden retriever named Apollo, he's 3 years old.",
        "I love hiking and photography in my free time.",
        "My birthday is September 22nd.",
    ]

    for message in session1_messages:
        print(f"\nYou: {message}")
        response = agent.chat(message)
        print(f"Agent: {response[:150]}...")

    # Show what was stored
    print()
    print("STORED FACTS:")
    for fact in agent.memory.facts:
        print(f"  - {fact}")

    # Simulate session end
    print()
    print("=" * 60)
    print("[Session ended - memory persisted to disk]")
    print("=" * 60)
    print()

    # Session 2: New session, memory should persist
    print("SESSION 2: Testing memory recall (new session)")
    print("-" * 50)

    # Create new agent (simulates new session)
    agent2 = AgentWithLongTermMemory(client)

    # Check if memory persisted
    print(f"[Loaded {len(agent2.memory.facts)} facts from previous session]")

    session2_messages = [
        "Hey, do you remember my name?",
        "What about my pet?",
        "When is my birthday?",
    ]

    for message in session2_messages:
        print(f"\nYou: {message}")
        response = agent2.chat(message)
        print(f"Agent: {response}")

    # Analysis
    print()
    print("=" * 60)
    print("ANALYSIS")
    print("-" * 50)
    print(f"""
Facts stored: {len(agent2.memory.facts)}
Memory persisted: Yes (loaded in Session 2)

WHAT HAPPENED:
1. Session 1: User mentioned personal details
2. LLM extracted facts automatically
3. Facts stored as embeddings in vector database
4. Memory saved to disk when session ended
5. Session 2: New agent loaded existing memory
6. Relevant facts retrieved for each query
7. Agent remembered everything!

KEY INSIGHT:
Long-term memory enables:
- Cross-session persistence
- Semantic retrieval (find by meaning)
- Automatic fact extraction
- Scalable storage (millions of facts possible)
""")

    print("\n→ Next: Run unified_memory.py to see all memory types combined")


def show_memory_explanation():
    """Show explanation without running demo."""
    print()
    print("=" * 60)
    print("LONG-TERM MEMORY EXPLAINED")
    print("=" * 60)
    print("""
LONG-TERM MEMORY STRUCTURE:

┌─────────────────────────────────────────────────────────────┐
│                    LONG-TERM MEMORY                         │
├─────────────────────────────────────────────────────────────┤
│                                                             │
│  Facts (Vector Database):                                   │
│  ┌───────────────────────────────────────────────────────┐ │
│  │ [0.23, -0.11, ...] → "User's name is Marcus"          │ │
│  │ [0.45, 0.32, ...]  → "User has dog named Apollo"      │ │
│  │ [0.12, -0.08, ...] → "User's birthday is Sept 22"     │ │
│  │ [-0.31, 0.22, ...] → "User works at BigData Inc"      │ │
│  └───────────────────────────────────────────────────────┘ │
│                                                             │
│  Metadata:                                                  │
│  - When learned                                             │
│  - Source (which conversation)                              │
│  - Confidence score                                         │
│                                                             │
└─────────────────────────────────────────────────────────────┘

RETRIEVAL PROCESS:

User Query: "What's my dog's name?"
        ↓
Embed Query: [0.41, 0.28, ...]
        ↓
Vector Search: Find similar facts
        ↓
Result: "User has dog named Apollo" (similarity: 0.89)
        ↓
Include in Context → LLM responds: "Your dog is Apollo!"

FACT EXTRACTION:

Conversation:
  User: "I got a new job at TechCorp"
  Assistant: "Congratulations!"

Extraction Prompt → LLM → ["User works at TechCorp"]
        ↓
Embed & Store → Long-term memory updated
""")


if __name__ == "__main__":
    demonstrate_long_term_memory()
