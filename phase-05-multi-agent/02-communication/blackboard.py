"""
Blackboard Communication: Publish/Subscribe Pattern

WHY THIS EXISTS:
This demonstrates the publish/subscribe (pub/sub) pattern where agents
subscribe to topics and publish updates. Combines benefits of shared
memory and message passing.

UNDER THE HOOD:
Agents don't send direct messages. Instead, they publish to topics
and subscribe to topics they care about. This decouples senders from receivers.

RUN THIS:
    python3 blackboard.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Agents publish to topics, not specific recipients
- Agents subscribe only to topics they need
- Loose coupling enables flexible workflows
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
import time
from dataclasses import dataclass, field
from typing import Dict, List, Set
from datetime import datetime
from collections import defaultdict

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

@dataclass
class Publication:
    """A publication to a topic."""
    topic: str
    content: str
    author: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class Blackboard:
    """
    A blackboard/pub-sub system for agent communication.

    UNDER THE HOOD:
    This combines the best of shared memory and message passing:
    - Like shared memory: central store of information
    - Like message passing: agents only see what they subscribe to

    Pattern: PUBLISH/SUBSCRIBE (Blackboard Architecture)
    - Agents publish to TOPICS
    - Agents subscribe to TOPICS
    - Loose coupling: publishers don't know subscribers
    """

    def __init__(self):
        self.topics: Dict[str, List[Publication]] = defaultdict(list)
        self.subscriptions: Dict[str, Set[str]] = defaultdict(set)  # agent -> topics
        self.all_publications: List[Publication] = []

    def subscribe(self, agent: str, topics: List[str]):
        """Subscribe an agent to topics."""
        for topic in topics:
            self.subscriptions[agent].add(topic)

    def publish(self, topic: str, content: str, author: str):
        """Publish content to a topic."""
        pub = Publication(topic=topic, content=content, author=author)
        self.topics[topic].append(pub)
        self.all_publications.append(pub)

    def get_subscribed_content(self, agent: str) -> Dict[str, List[Publication]]:
        """Get all content from topics an agent is subscribed to."""
        result = {}
        for topic in self.subscriptions[agent]:
            if topic in self.topics:
                result[topic] = self.topics[topic]
        return result

    def format_for_agent(self, agent: str) -> str:
        """Format subscribed content for an agent prompt."""
        subscribed = self.get_subscribed_content(agent)

        if not subscribed:
            return f"BLACKBOARD ({agent}'s subscriptions): No updates yet"

        formatted = f"BLACKBOARD ({agent}'s subscriptions):\n"
        for topic, publications in subscribed.items():
            formatted += f"\n=== TOPIC: {topic} ===\n"
            for pub in publications:
                formatted += f"[{pub.author}]: {pub.content}\n"

        return formatted

    def get_all_topics(self) -> List[str]:
        """Get all available topics."""
        return list(self.topics.keys())


class BlackboardAgent:
    """
    An agent that communicates via publish/subscribe.

    UNDER THE HOOD:
    The agent subscribes to topics it cares about, reads updates
    from those topics, and publishes its own findings to topics
    that other agents might care about.
    """

    def __init__(
        self,
        name: str,
        role: str,
        subscribed_topics: List[str],
        publish_topic: str,
        client: OllamaClient
    ):
        self.name = name
        self.role = role
        self.subscribed_topics = subscribed_topics
        self.publish_topic = publish_topic
        self.client = client

    def execute(self, task: str, blackboard: Blackboard) -> str:
        """
        Execute task using blackboard for communication.

        UNDER THE HOOD:
        1. Read from subscribed topics
        2. Make LLM call
        3. Publish output to designated topic
        """

        # Get subscribed content
        context = blackboard.format_for_agent(self.name)

        prompt = f"""You are a {self.role}. Your name is {self.name}.

You are subscribed to these topics: {self.subscribed_topics}
You will publish your output to: {self.publish_topic}

{context}

YOUR TASK:
{task}

Provide your output. It will automatically be published to '{self.publish_topic}'."""

        start_time = time.time()

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        output = response.content[0].text
        elapsed = time.time() - start_time

        # Publish to designated topic
        blackboard.publish(self.publish_topic, output, self.name)

        return output


def run_blackboard_demo(client: OllamaClient, task: str) -> dict:
    """
    Demonstrate publish/subscribe communication pattern.

    UNDER THE HOOD - The Pattern:
    1. Set up blackboard with topics
    2. Agents subscribe to topics they need
    3. Agents publish to topics others might need
    4. Loose coupling: agents don't know each other
    """

    print("\n" + "="*60)
    print("UNDER THE HOOD: Blackboard/Pub-Sub Communication")
    print("="*60)
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │              PUBLISH/SUBSCRIBE PATTERN                      │
    │                                                             │
    │                    ┌─────────────┐                         │
    │                    │  BLACKBOARD │                         │
    │                    │             │                         │
    │                    │ [tasks]     │                         │
    │                    │ [research]  │                         │
    │                    │ [analysis]  │                         │
    │                    │ [critique]  │                         │
    │                    │ [final]     │                         │
    │                    └──────┬──────┘                         │
    │                           │                                 │
    │         ┌─────────────────┼─────────────────┐              │
    │         │                 │                 │              │
    │    ┌────▼────┐      ┌────▼────┐      ┌────▼────┐         │
    │    │RESEARCHER│      │ ANALYST │      │ CRITIC  │         │
    │    │          │      │         │      │         │         │
    │    │subscribes│      │subscribes│     │subscribes│        │
    │    │ [tasks]  │      │[research]│     │[research]│        │
    │    │          │      │         │      │[analysis]│        │
    │    │publishes │      │publishes│      │         │         │
    │    │[research]│      │[analysis]│     │publishes│         │
    │    └──────────┘      └─────────┘      │[critique]│        │
    │                                        └─────────┘         │
    │                                                             │
    │    KEY INSIGHT: Agents are DECOUPLED!                      │
    │    They publish/subscribe to TOPICS, not each other.       │
    └─────────────────────────────────────────────────────────────┘
    """)

    # Initialize blackboard
    blackboard = Blackboard()

    # Publish initial task
    blackboard.publish("tasks", task, "System")

    # Create agents with their subscriptions and publish topics
    researcher = BlackboardAgent(
        name="Researcher",
        role="Expert Researcher who finds facts, data, and evidence",
        subscribed_topics=["tasks"],
        publish_topic="research",
        client=client
    )
    blackboard.subscribe("Researcher", ["tasks"])

    analyst = BlackboardAgent(
        name="Analyst",
        role="Data Analyst who identifies patterns and draws insights",
        subscribed_topics=["tasks", "research"],
        publish_topic="analysis",
        client=client
    )
    blackboard.subscribe("Analyst", ["tasks", "research"])

    critic = BlackboardAgent(
        name="Critic",
        role="Critical Reviewer who finds weaknesses and counterarguments",
        subscribed_topics=["research", "analysis"],
        publish_topic="critique",
        client=client
    )
    blackboard.subscribe("Critic", ["research", "analysis"])

    synthesizer = BlackboardAgent(
        name="Synthesizer",
        role="Expert who combines diverse viewpoints into balanced conclusions",
        subscribed_topics=["research", "analysis", "critique"],
        publish_topic="final",
        client=client
    )
    blackboard.subscribe("Synthesizer", ["research", "analysis", "critique"])

    results = []

    # Execute agents in order
    agents = [
        (researcher, "Research the topic from 'tasks'. Find 3-5 key facts."),
        (analyst, "Analyze the research findings. Identify patterns and implications."),
        (critic, "Review the research and analysis. Find weaknesses or counterarguments."),
        (synthesizer, "Synthesize all perspectives into a balanced summary (2-3 paragraphs).")
    ]

    for agent, agent_task in agents:
        print(f"\n" + "-"*60)
        print(f"{'🔬' if agent.name == 'Researcher' else '📊' if agent.name == 'Analyst' else '🔍' if agent.name == 'Critic' else '✨'} {agent.name}")
        print(f"   Subscribed to: {agent.subscribed_topics}")
        print(f"   Publishing to: {agent.publish_topic}")
        print("-"*60)

        start = time.time()
        output = agent.execute(agent_task, blackboard)
        elapsed = time.time() - start

        print(f"   Completed in {elapsed:.1f}s")
        print(f"   Output preview: {output[:100]}...")

        results.append({
            "agent": agent.name,
            "subscribed_to": agent.subscribed_topics,
            "published_to": agent.publish_topic,
            "time_seconds": elapsed
        })

    total_time = sum(r["time_seconds"] for r in results)

    # Get final output
    final_output = blackboard.topics["final"][-1].content if blackboard.topics["final"] else ""

    return {
        "approach": "blackboard_pubsub",
        "task": task,
        "topics": {
            topic: [{"author": p.author, "content": p.content[:200]} for p in pubs]
            for topic, pubs in blackboard.topics.items()
        },
        "agent_results": results,
        "final_output": final_output,
        "total_time_seconds": total_time,
        "api_calls": len(results)
    }


def demonstrate_blackboard():
    """Demonstrate blackboard/pub-sub communication."""

    print("="*60)
    print("BLACKBOARD: Publish/Subscribe Pattern")
    print("="*60)

    client = get_client()

    task = """Evaluate the impact of social media on mental health.
    Consider both positive and negative effects, and suggest balanced approaches."""

    print(f"\nTask: {task[:80]}...")

    result = run_blackboard_demo(client, task)

    # Summary
    print("\n" + "="*60)
    print("BLACKBOARD/PUB-SUB APPROACH: Summary")
    print("="*60)

    print(f"""
WHAT HAPPENED:
1. Task published to 'tasks' topic
2. Researcher subscribed to 'tasks', published to 'research'
3. Analyst subscribed to 'tasks' + 'research', published to 'analysis'
4. Critic subscribed to 'research' + 'analysis', published to 'critique'
5. Synthesizer subscribed to all findings, published to 'final'

STATISTICS:
- API calls: {result['api_calls']}
- Total time: {result['total_time_seconds']:.1f}s
- Topics created: {list(result['topics'].keys())}

THE PUB/SUB PATTERN:

    Benefits:
    ✅ Loose coupling (agents don't know each other)
    ✅ Flexible subscriptions (easy to add new agents)
    ✅ Natural topic organization
    ✅ Agents only see relevant information

    Trade-offs:
    ⚠️ Topic management overhead
    ⚠️ Harder to trace specific interactions
    ⚠️ Order of execution still matters

COMPARISON:
| Pattern        | Coupling | Privacy | Complexity |
|----------------|----------|---------|------------|
| Shared Memory  | Tight    | None    | Low        |
| Message Passing| Medium   | High    | Medium     |
| Pub/Sub        | Loose    | Medium  | Medium     |

WHEN TO USE:
- When agents shouldn't know about each other
- When new agents might be added dynamically
- When information naturally organizes into topics
- Event-driven architectures

UNDER THE HOOD:
The "blackboard" is a dict of topics, each containing publications.
Agents only see topics they've subscribed to. Publishing is just
appending to a topic's list. The "magic" is organization by topic.

→ This completes the communication patterns module!
""")

    # Show final output
    print("\n" + "="*60)
    print("FINAL OUTPUT:")
    print("="*60)
    print(result["final_output"])

    # Save results
    results_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(results_dir, "..", "results", "blackboard_results.json")

    with open(results_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n\nResults saved to results/blackboard_results.json")

    return result


if __name__ == "__main__":
    demonstrate_blackboard()