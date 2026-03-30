"""
Message Passing Communication: Direct Agent-to-Agent

WHY THIS EXISTS:
This demonstrates how agents can communicate through explicit messages.
Unlike shared memory, agents send targeted messages to specific recipients.

UNDER THE HOOD:
Message passing is about ROUTING. Each agent can send to specific others.
Messages have senders, recipients, and content. More complex but more controlled.

RUN THIS:
    python3 message_passing.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Agents send messages to specific recipients
- Message queue manages communication
- More control over information flow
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
from typing import Dict, List, Optional
from datetime import datetime
from collections import defaultdict

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

@dataclass
class Message:
    """A message between agents."""
    sender: str
    recipient: str
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    message_type: str = "default"  # can be "request", "response", "broadcast"


class MessageQueue:
    """
    A message queue for agent communication.

    UNDER THE HOOD:
    This is a routing system. Messages are stored by recipient,
    so each agent only sees messages addressed to them.

    Pattern: ACTOR MODEL / MESSAGE PASSING
    - Agents don't share state
    - Communication via explicit messages
    - Each agent has an inbox
    """

    def __init__(self):
        self.inboxes: Dict[str, List[Message]] = defaultdict(list)
        self.all_messages: List[Message] = []

    def send(self, message: Message):
        """Send a message to a recipient's inbox."""
        self.inboxes[message.recipient].append(message)
        self.all_messages.append(message)

    def broadcast(self, sender: str, content: str, recipients: List[str]):
        """Send a message to multiple recipients."""
        for recipient in recipients:
            msg = Message(
                sender=sender,
                recipient=recipient,
                content=content,
                message_type="broadcast"
            )
            self.send(msg)

    def get_messages(self, recipient: str, clear: bool = True) -> List[Message]:
        """Get all messages for a recipient."""
        messages = self.inboxes[recipient].copy()
        if clear:
            self.inboxes[recipient] = []
        return messages

    def format_inbox(self, recipient: str) -> str:
        """Format inbox contents for an agent prompt."""
        messages = self.inboxes[recipient]
        if not messages:
            return "INBOX: No messages"

        formatted = f"INBOX ({len(messages)} messages):\n"
        for i, msg in enumerate(messages, 1):
            formatted += f"\n--- Message {i} ---\n"
            formatted += f"From: {msg.sender}\n"
            formatted += f"Type: {msg.message_type}\n"
            formatted += f"Content:\n{msg.content}\n"
        return formatted


class MessagePassingAgent:
    """
    An agent that communicates via message passing.

    UNDER THE HOOD:
    The agent receives messages from its inbox, processes them,
    and can send messages to other agents. The LLM decides what
    messages to send based on its task.
    """

    def __init__(self, name: str, role: str, client: OllamaClient):
        self.name = name
        self.role = role
        self.client = client

    def execute(
        self,
        task: str,
        queue: MessageQueue,
        can_send_to: List[str] = None
    ) -> Dict:
        """
        Execute task, processing inbox and optionally sending messages.

        UNDER THE HOOD:
        1. Read messages from inbox
        2. Make LLM call with messages as context
        3. LLM decides what output to produce
        4. Optionally send messages to other agents
        """

        # Get inbox
        inbox_content = queue.format_inbox(self.name)

        # Build prompt
        send_instructions = ""
        if can_send_to:
            send_instructions = f"""
You can send messages to these agents: {', '.join(can_send_to)}
If you want to send a message, include it at the end in this format:
SEND TO [agent_name]: [your message]
"""

        prompt = f"""You are a {self.role}. Your name is {self.name}.

{inbox_content}

YOUR TASK:
{task}
{send_instructions}
Provide your main output first, then any messages you want to send."""

        start_time = time.time()

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        output = response.content[0].text
        elapsed = time.time() - start_time

        # Parse any outgoing messages
        messages_sent = []
        if can_send_to:
            lines = output.split('\n')
            for line in lines:
                if line.startswith("SEND TO "):
                    try:
                        # Parse "SEND TO agent_name: message"
                        rest = line[8:]  # Remove "SEND TO "
                        recipient, content = rest.split(":", 1)
                        recipient = recipient.strip()
                        content = content.strip()

                        if recipient in can_send_to:
                            msg = Message(
                                sender=self.name,
                                recipient=recipient,
                                content=content,
                                message_type="direct"
                            )
                            queue.send(msg)
                            messages_sent.append({"to": recipient, "content": content[:100]})
                    except ValueError:
                        pass  # Malformed message, skip

        # Clear inbox after processing
        queue.get_messages(self.name, clear=True)

        return {
            "agent": self.name,
            "output": output,
            "time_seconds": elapsed,
            "messages_sent": messages_sent
        }


def run_message_passing_demo(client: OllamaClient, task: str) -> dict:
    """
    Demonstrate message passing communication pattern.

    UNDER THE HOOD - The Pattern:
    1. Initialize message queue
    2. Send initial task as message to first agent
    3. Agents process inbox, do work, send messages
    4. Continue until workflow complete
    """

    print("\n" + "="*60)
    print("UNDER THE HOOD: Message Passing Communication")
    print("="*60)
    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │              MESSAGE PASSING PATTERN                        │
    │                                                             │
    │    ┌──────────┐         ┌──────────┐         ┌──────────┐ │
    │    │COORDINATOR│ ──────▶│RESEARCHER│ ──────▶│ ANALYST  │ │
    │    │          │◀─────── │          │◀─────── │          │ │
    │    └──────────┘         └──────────┘         └──────────┘ │
    │         │                                          │       │
    │         │                                          │       │
    │         └──────────────────────────────────────────┘       │
    │                                                             │
    │    KEY INSIGHT: Agents send TARGETED messages!             │
    │    Unlike shared memory, communication is explicit.        │
    │                                                             │
    │    Each agent has an INBOX - they only see messages        │
    │    addressed specifically to them.                          │
    └─────────────────────────────────────────────────────────────┘
    """)

    # Initialize message queue
    queue = MessageQueue()

    # Create agents
    coordinator = MessagePassingAgent(
        name="Coordinator",
        role="Project Coordinator who delegates tasks and synthesizes results",
        client=client
    )

    researcher = MessagePassingAgent(
        name="Researcher",
        role="Expert Researcher who finds facts and data",
        client=client
    )

    analyst = MessagePassingAgent(
        name="Analyst",
        role="Data Analyst who identifies patterns and insights",
        client=client
    )

    results = []

    # Step 1: Coordinator sends task to Researcher
    print("\n" + "-"*60)
    print("📋 COORDINATOR sends task message to RESEARCHER")
    print("-"*60)

    queue.send(Message(
        sender="System",
        recipient="Coordinator",
        content=f"New task: {task}",
        message_type="request"
    ))

    coord_result = coordinator.execute(
        "You received a new task. Send a research request to the Researcher with specific questions to investigate.",
        queue,
        can_send_to=["Researcher"]
    )
    results.append(coord_result)
    print(f"   Coordinator completed in {coord_result['time_seconds']:.1f}s")
    print(f"   Messages sent: {len(coord_result['messages_sent'])}")

    # Step 2: Researcher processes inbox and does research
    print("\n" + "-"*60)
    print("🔬 RESEARCHER receives message, does research, replies")
    print("-"*60)

    research_result = researcher.execute(
        "Check your inbox for the research request. Do the research and send findings to the Analyst.",
        queue,
        can_send_to=["Analyst", "Coordinator"]
    )
    results.append(research_result)
    print(f"   Researcher completed in {research_result['time_seconds']:.1f}s")
    print(f"   Messages sent: {len(research_result['messages_sent'])}")

    # Step 3: Analyst processes inbox and analyzes
    print("\n" + "-"*60)
    print("📊 ANALYST receives research, analyzes, sends back to Coordinator")
    print("-"*60)

    analysis_result = analyst.execute(
        "Check your inbox for research findings. Analyze them and send insights to the Coordinator.",
        queue,
        can_send_to=["Coordinator"]
    )
    results.append(analysis_result)
    print(f"   Analyst completed in {analysis_result['time_seconds']:.1f}s")
    print(f"   Messages sent: {len(analysis_result['messages_sent'])}")

    # Step 4: Coordinator synthesizes
    print("\n" + "-"*60)
    print("✨ COORDINATOR receives analysis, creates final summary")
    print("-"*60)

    # Send a synthesis request to coordinator's inbox
    queue.send(Message(
        sender="System",
        recipient="Coordinator",
        content="All agents have completed. Please synthesize the findings into a final summary.",
        message_type="request"
    ))

    final_result = coordinator.execute(
        "Check your inbox for all reports. Create a comprehensive final summary (2-3 paragraphs).",
        queue,
        can_send_to=[]
    )
    results.append(final_result)
    print(f"   Coordinator completed in {final_result['time_seconds']:.1f}s")

    total_time = sum(r["time_seconds"] for r in results)

    return {
        "approach": "message_passing",
        "task": task,
        "agent_results": results,
        "all_messages": [
            {"sender": m.sender, "recipient": m.recipient, "type": m.message_type, "preview": m.content[:100]}
            for m in queue.all_messages
        ],
        "final_output": final_result["output"],
        "total_time_seconds": total_time,
        "api_calls": len(results)
    }


def demonstrate_message_passing():
    """Demonstrate message passing communication."""

    print("="*60)
    print("MESSAGE PASSING: Direct Agent-to-Agent Communication")
    print("="*60)

    client = get_client()

    task = """Analyze the pros and cons of a 4-day work week for businesses.
    Consider productivity, employee wellbeing, costs, and implementation challenges."""

    print(f"\nTask: {task[:80]}...")

    result = run_message_passing_demo(client, task)

    # Summary
    print("\n" + "="*60)
    print("MESSAGE PASSING APPROACH: Summary")
    print("="*60)

    print(f"""
WHAT HAPPENED:
1. Coordinator received task, sent research request
2. Researcher did work, sent findings to Analyst
3. Analyst analyzed, sent insights to Coordinator
4. Coordinator synthesized everything

STATISTICS:
- API calls: {result['api_calls']}
- Total time: {result['total_time_seconds']:.1f}s
- Messages exchanged: {len(result['all_messages'])}

THE MESSAGE PASSING PATTERN:

    Benefits:
    ✅ Targeted communication (privacy)
    ✅ Clear information flow
    ✅ Agents only see what they need
    ✅ Audit trail of all messages

    Trade-offs:
    ⚠️ More complex routing logic
    ⚠️ Must define who can talk to whom
    ⚠️ Messages can get lost or delayed

COMPARISON TO SHARED MEMORY:
- Shared Memory: Everyone sees everything (broadcast)
- Message Passing: Targeted communication (unicast/multicast)

WHEN TO USE:
- When agents need different views of data
- When privacy matters
- When you need clear audit trails
- Complex workflows with specific handoffs

UNDER THE HOOD:
Each "agent" is still just an LLM call. The difference is:
1. Each agent only sees its inbox (not everything)
2. Agents explicitly decide what to send and to whom
3. A message queue routes messages to recipients

→ Next: See blackboard.py for the publish/subscribe pattern
""")

    # Show final output
    print("\n" + "="*60)
    print("FINAL OUTPUT:")
    print("="*60)
    print(result["final_output"])

    # Save results
    results_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(results_dir, "..", "results", "message_passing_results.json")

    with open(results_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n\nResults saved to results/message_passing_results.json")

    return result


if __name__ == "__main__":
    demonstrate_message_passing()