"""
Research Agent: Search → Read → Analyze → Summarize

WHY THIS EXISTS:
This is the capstone of Phase 3: a complete research agent
that chains multiple tools to accomplish a complex task.

THE WORKFLOW:
1. Search for relevant sources
2. Read/extract content from sources
3. Analyze the information
4. Synthesize a final report

RUN THIS:
    python3 research_agent.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- Multi-step research process
- Information accumulation
- Final synthesis from multiple sources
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
from typing import List, Dict

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# ============================================================
# RESEARCH AGENT TOOLS
# ============================================================

TOOLS = [
    {
        "name": "web_search",
        "description": """Searches the web for information on a topic.

Returns a list of relevant sources with titles, URLs, and snippets.
Use this FIRST to discover what information is available.
Then use read_webpage to get full content from specific URLs.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query. Be specific. Example: 'latest advancements in quantum computing 2024'"
                },
                "num_results": {
                    "type": "integer",
                    "description": "Number of results (1-10). Default: 5"
                }
            },
            "required": ["query"]
        }
    },
    {
        "name": "read_webpage",
        "description": """Reads and extracts the main content from a webpage URL.

Returns the text content of the page.
Use this AFTER web_search to get full content from promising sources.
The URL must be from web_search results.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "URL to read. Must be a valid URL from search results."
                }
            },
            "required": ["url"]
        }
    },
    {
        "name": "extract_facts",
        "description": """Extracts and organizes key facts from text content.

Use this to process content from read_webpage.
Returns structured facts that can be used for the final report.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "content": {
                    "type": "string",
                    "description": "Text content to analyze"
                },
                "focus_areas": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific aspects to focus on. Example: ['benefits', 'challenges', 'timeline']"
                }
            },
            "required": ["content"]
        }
    },
    {
        "name": "save_note",
        "description": """Saves a research note for later synthesis.

Use this to accumulate findings as you research.
Notes are stored and available for the final report.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Brief title for the note"
                },
                "content": {
                    "type": "string",
                    "description": "The note content"
                },
                "source": {
                    "type": "string",
                    "description": "Source of the information"
                },
                "reliability": {
                    "type": "string",
                    "enum": ["high", "medium", "low"],
                    "description": "Reliability assessment of the source"
                }
            },
            "required": ["title", "content"]
        }
    },
    {
        "name": "generate_research_report",
        "description": """Generates the final research report.

Call this LAST, after gathering and saving all notes.
Synthesizes all saved notes into a comprehensive report.""",
        "input_schema": {
            "type": "object",
            "properties": {
                "topic": {
                    "type": "string",
                    "description": "The main research topic"
                },
                "report_type": {
                    "type": "string",
                    "enum": ["summary", "detailed", "executive"],
                    "description": "Type of report to generate"
                }
            },
            "required": ["topic"]
        }
    }
]


# ============================================================
# SIMULATED WEB CONTENT (for demonstration)
# ============================================================

SEARCH_RESULTS = {
    "quantum computing": [
        {
            "title": "Quantum Computing Breakthroughs in 2024",
            "url": "https://techreview.example.com/quantum-2024",
            "snippet": "Major advances in error correction and qubit stability mark 2024 as a pivotal year for quantum computing..."
        },
        {
            "title": "IBM Announces 1000-Qubit Processor",
            "url": "https://news.example.com/ibm-quantum",
            "snippet": "IBM's latest quantum processor achieves 1000 qubits with significantly reduced error rates..."
        },
        {
            "title": "Google's Quantum Supremacy Claims Verified",
            "url": "https://science.example.com/google-quantum",
            "snippet": "Independent researchers confirm Google's quantum computer solved a problem in 3 minutes that would take classical computers 10,000 years..."
        },
        {
            "title": "Practical Applications of Quantum Computing",
            "url": "https://industry.example.com/quantum-apps",
            "snippet": "From drug discovery to financial modeling, quantum computing is finding real-world applications..."
        }
    ],
    "AI agents": [
        {
            "title": "The Rise of Autonomous AI Agents",
            "url": "https://ai.example.com/agents-2024",
            "snippet": "Autonomous agents that can plan, use tools, and accomplish complex tasks are transforming how we interact with AI..."
        },
        {
            "title": "Building Reliable AI Agents: Best Practices",
            "url": "https://dev.example.com/agent-patterns",
            "snippet": "Key patterns for building production-ready AI agents including error handling, tool design, and memory management..."
        },
        {
            "title": "Multi-Agent Systems in Enterprise",
            "url": "https://enterprise.example.com/multi-agent",
            "snippet": "How companies are deploying multi-agent systems for customer service, research, and automation..."
        }
    ]
}

WEBPAGE_CONTENT = {
    "https://techreview.example.com/quantum-2024": """
    # Quantum Computing Breakthroughs in 2024

    2024 has been a transformative year for quantum computing. Key developments include:

    ## Error Correction Advances
    Scientists at MIT have achieved error rates below the threshold needed for practical quantum computation.
    This breakthrough uses a new surface code that requires 50% fewer physical qubits per logical qubit.

    ## Hardware Improvements
    - IBM's 1000-qubit Condor processor
    - Google's improved Sycamore with 99.5% gate fidelity
    - IonQ's trapped ion system with record coherence times

    ## Real-World Applications
    Pharmaceutical companies are using quantum computers for drug discovery, with Roche reporting
    a 40% speedup in molecular simulations.

    ## Challenges Remaining
    - Cost: Quantum computers still require expensive cooling systems
    - Scale: Most algorithms need millions of qubits
    - Software: Quantum programming remains specialized
    """,

    "https://news.example.com/ibm-quantum": """
    # IBM Announces 1000-Qubit Processor

    IBM has unveiled its Condor quantum processor, achieving 1,121 qubits in a single chip.

    ## Technical Specifications
    - 1,121 superconducting qubits
    - Cross-chip error correction
    - Modular design allowing for scaling

    ## Performance Metrics
    The processor demonstrates a 3x improvement in circuit depth compared to the previous
    generation, enabling more complex algorithms to run before errors accumulate.

    ## Industry Impact
    This milestone puts IBM on track for their goal of 100,000 qubits by 2033.
    Partners including ExxonMobil and JPMorgan are testing applications.
    """,

    "https://ai.example.com/agents-2024": """
    # The Rise of Autonomous AI Agents

    AI agents represent a paradigm shift from conversational AI to action-oriented AI.

    ## What Makes an Agent
    - Planning: Breaking complex tasks into steps
    - Tool Use: Interacting with external systems
    - Memory: Maintaining context across interactions
    - Reflection: Learning from outcomes

    ## Key Capabilities
    Agents can now:
    - Research topics across multiple sources
    - Write and debug code
    - Manage calendars and emails
    - Control smart home devices

    ## Challenges
    - Reliability: Agents can make mistakes that compound
    - Safety: Autonomous actions need guardrails
    - Cost: Multiple LLM calls increase expenses
    """
}


# Research notes storage (simulating persistent storage)
research_notes: List[Dict] = []


def execute_tool(tool_name: str, tool_input: dict) -> str:
    """Execute a research tool."""

    if tool_name == "web_search":
        query = tool_input["query"].lower()
        num_results = tool_input.get("num_results", 5)

        # Find matching results
        results = []
        for topic, topic_results in SEARCH_RESULTS.items():
            if topic in query or any(word in query for word in topic.split()):
                results.extend(topic_results)

        if not results:
            # Return generic results for any query
            results = SEARCH_RESULTS.get("quantum computing", [])[:2]

        return json.dumps({
            "query": query,
            "results_count": len(results[:num_results]),
            "results": results[:num_results]
        })

    elif tool_name == "read_webpage":
        url = tool_input["url"]

        content = WEBPAGE_CONTENT.get(url)
        if content:
            return json.dumps({
                "url": url,
                "status": "success",
                "content": content,
                "word_count": len(content.split())
            })
        return json.dumps({
            "url": url,
            "status": "error",
            "error": "Could not retrieve content"
        })

    elif tool_name == "extract_facts":
        content = tool_input["content"]
        focus_areas = tool_input.get("focus_areas", [])

        # Simulate fact extraction
        lines = [l.strip() for l in content.split('\n') if l.strip() and not l.startswith('#')]
        facts = [l for l in lines if len(l) > 30][:5]

        return json.dumps({
            "facts_extracted": len(facts),
            "facts": facts,
            "focus_areas_found": focus_areas
        })

    elif tool_name == "save_note":
        note = {
            "id": len(research_notes) + 1,
            "title": tool_input["title"],
            "content": tool_input["content"],
            "source": tool_input.get("source", "Unknown"),
            "reliability": tool_input.get("reliability", "medium"),
            "timestamp": datetime.now().isoformat()
        }
        research_notes.append(note)

        return json.dumps({
            "status": "saved",
            "note_id": note["id"],
            "total_notes": len(research_notes)
        })

    elif tool_name == "generate_research_report":
        topic = tool_input["topic"]
        report_type = tool_input.get("report_type", "summary")

        if not research_notes:
            return json.dumps({
                "error": "No research notes saved. Please gather information first."
            })

        report = {
            "title": f"Research Report: {topic}",
            "type": report_type,
            "generated_at": datetime.now().isoformat(),
            "sources_count": len(research_notes),
            "notes_summary": [
                {"title": n["title"], "reliability": n["reliability"]}
                for n in research_notes
            ],
            "full_notes": research_notes
        }

        return json.dumps(report)

    return json.dumps({"error": f"Unknown tool: {tool_name}"})


def run_research_agent(client: OllamaClient, research_query: str) -> dict:
    """
    Run the research agent on a query.

    The agent will:
    1. Search for sources
    2. Read relevant pages
    3. Extract and save notes
    4. Generate a report
    """
    global research_notes
    research_notes = []  # Reset notes for new research

    messages = [{"role": "user", "content": research_query}]
    tool_history = []
    max_turns = 15

    system_prompt = """You are a thorough research agent. Your job is to research topics comprehensively.

RESEARCH WORKFLOW:
1. SEARCH: Use web_search to find relevant sources (do this first)
2. READ: Use read_webpage to get content from 2-3 of the most promising sources
3. EXTRACT: Use extract_facts to identify key information from each source
4. SAVE: Use save_note to record important findings with source attribution
5. REPORT: Use generate_research_report to create the final synthesis

IMPORTANT:
- Always cite sources
- Save notes as you go (don't wait until the end)
- Read multiple sources for balanced perspective
- Be thorough but efficient
- Generate the report only after gathering sufficient information"""

    for turn in range(max_turns):
        response = client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=2000,
            system=system_prompt,
            tools=TOOLS,
            messages=messages
        )

        if response.stop_reason == "end_turn":
            final_text = ""
            for block in response.content:
                if hasattr(block, "text"):
                    final_text += block.text
            return {
                "query": research_query,
                "tool_history": tool_history,
                "research_notes": research_notes,
                "response": final_text,
                "turns": turn + 1
            }

        # Process tool calls
        assistant_content = response.content
        tool_results = []

        for block in assistant_content:
            if block.type == "tool_use":
                tool_name = block.name
                tool_input = block.input

                print(f"  [{turn+1}] 🔧 {tool_name}")

                result = execute_tool(tool_name, tool_input)
                result_json = json.loads(result)

                tool_history.append({
                    "turn": turn + 1,
                    "tool": tool_name,
                    "input_summary": str(tool_input)[:100],
                    "output_summary": str(result_json)[:100]
                })

                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result
                })

        messages.append({"role": "assistant", "content": assistant_content})
        messages.append({"role": "user", "content": tool_results})

    return {
        "query": research_query,
        "tool_history": tool_history,
        "research_notes": research_notes,
        "response": "Max turns reached",
        "turns": max_turns
    }


def demonstrate_research_agent():
    """Demonstrate the full research agent."""
    print("=" * 60)
    print("RESEARCH AGENT: Search → Read → Analyze → Summarize")
    print("=" * 60)
    print()

    client = get_client()

    research_query = """Research the latest breakthroughs in quantum computing.
    I want to understand:
    1. What are the major technical advances?
    2. Which companies are leading?
    3. What are the practical applications?
    4. What challenges remain?

    Please provide a comprehensive research report."""

    print("📋 RESEARCH QUERY:")
    print(f"   {research_query[:100]}...")
    print()
    print("🔄 Research in progress...")
    print("-" * 60)

    result = run_research_agent(client, research_query)

    # Show tool history
    print()
    print("-" * 60)
    print(f"\n📊 TOOL HISTORY ({len(result['tool_history'])} calls):")

    for item in result['tool_history']:
        print(f"  Turn {item['turn']}: {item['tool']}")

    # Show research notes
    print(f"\n📝 RESEARCH NOTES COLLECTED ({len(result['research_notes'])}):")
    for note in result['research_notes']:
        print(f"  • {note['title']} (reliability: {note['reliability']})")

    # Show final response
    print(f"\n📄 FINAL REPORT:")
    print("-" * 60)
    print(result['response'][:1000])
    if len(result['response']) > 1000:
        print("...")

    # Summary
    print()
    print("=" * 60)
    print("ANALYSIS: The Research Agent Pattern")
    print("=" * 60)
    print(f"""
RESEARCH COMPLETED:
- Turns: {result['turns']}
- Tool calls: {len(result['tool_history'])}
- Notes saved: {len(result['research_notes'])}

THE RESEARCH AGENT WORKFLOW:

┌─────────────────────────────────────────────────────────────┐
│                                                             │
│  "Research quantum computing breakthroughs"                │
│           │                                                 │
│           ▼                                                 │
│   ┌─────────────────┐                                      │
│   │   web_search    │ ──→ Found 4 relevant sources        │
│   │ "quantum 2024"  │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │  read_webpage   │ ──→ Content from techreview.com     │
│   │ (source #1)     │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │  extract_facts  │ ──→ 5 key facts identified          │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │   save_note     │ ──→ Note #1 saved                   │
│   │ "Breakthroughs" │                                      │
│   └────────┬────────┘                                      │
│            │                                                │
│            ▼                                                │
│         (repeat for more sources...)                        │
│            │                                                │
│            ▼                                                │
│   ┌─────────────────┐                                      │
│   │generate_report  │ ──→ Comprehensive synthesis         │
│   │ (all notes)     │                                      │
│   └─────────────────┘                                      │
│                                                             │
└─────────────────────────────────────────────────────────────┘

KEY PATTERNS DEMONSTRATED:

1. INFORMATION ACCUMULATION
   The agent gathers information incrementally,
   saving notes as it goes rather than trying to
   remember everything.

2. MULTI-SOURCE SYNTHESIS
   Multiple sources are read and compared,
   leading to a balanced final report.

3. STRUCTURED WORKFLOW
   The system prompt guides the agent through
   a logical research process.

4. TOOL COMPOSITION
   Simple tools (search, read, save) combine
   to create powerful capability (research).

THIS IS AN AGENT:
- It has a GOAL (research a topic)
- It PLANS (what sources to read)
- It ACTS (uses tools)
- It REMEMBERS (saves notes)
- It SYNTHESIZES (generates report)

→ Phase 3 Complete! You've learned:
  - Why tools matter (grounded responses)
  - How to design tools (good schemas)
  - How to handle errors (graceful fallback)
  - How to chain tools (complex workflows)

→ Next: Phase 4 - Planning & Reasoning
""")

    # Save results
    with open("results/research_agent_results.json", "w") as f:
        json.dump({
            "query": result["query"],
            "tool_history": result["tool_history"],
            "research_notes": result["research_notes"],
            "response_preview": result["response"][:500],
            "turns": result["turns"]
        }, f, indent=2)

    print("\nResults saved to results/research_agent_results.json")


if __name__ == "__main__":
    demonstrate_research_agent()