"""
Real Example: A Complete Research Team

WHY THIS EXISTS:
This puts everything together - a complete multi-agent research team
that uses orchestration, communication, and specialized roles.
This is similar to what production systems like CrewAI provide.

UNDER THE HOOD:
This combines all the patterns:
- Role-based specialization (Phase 5 Module 1)
- Shared memory communication (Phase 5 Module 2)
- Hierarchical orchestration (Phase 5 Module 3)

RUN THIS:
    python3 research_team.py

REQUIREMENTS:
    Ollama running at OLLAMA_HOST (default http://localhost:11434)

OBSERVE:
- A complete research workflow
- Manager delegating to specialists
- Information flowing between agents
- Final synthesis of all work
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
from typing import Dict, List, Any, Optional
from datetime import datetime

load_dotenv()


def get_client() -> OllamaClient:
    """Get the Ollama client."""
    return OllamaClient()

# =============================================================================
# SHARED MEMORY - Central Knowledge Store
# =============================================================================

@dataclass
class TeamMemory:
    """
    Shared memory for the research team.

    UNDER THE HOOD:
    This is the "knowledge base" that all agents can access.
    It stores the task, all intermediate outputs, and the final result.
    """

    task: str = ""
    research_plan: str = ""
    research_findings: Dict[str, str] = field(default_factory=dict)
    analysis: str = ""
    critique: str = ""
    final_report: str = ""
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_context(self, include_sections: List[str] = None) -> str:
        """Format memory for agent context."""
        sections = include_sections or ["all"]

        context = f"RESEARCH TASK:\n{self.task}\n\n"

        if "plan" in sections or "all" in sections:
            if self.research_plan:
                context += f"RESEARCH PLAN:\n{self.research_plan}\n\n"

        if "findings" in sections or "all" in sections:
            if self.research_findings:
                context += "RESEARCH FINDINGS:\n"
                for source, finding in self.research_findings.items():
                    context += f"\n[{source}]:\n{finding}\n"
                context += "\n"

        if "analysis" in sections or "all" in sections:
            if self.analysis:
                context += f"ANALYSIS:\n{self.analysis}\n\n"

        if "critique" in sections or "all" in sections:
            if self.critique:
                context += f"CRITIQUE:\n{self.critique}\n\n"

        return context


# =============================================================================
# AGENT DEFINITIONS - The Team Members
# =============================================================================

@dataclass
class AgentRole:
    """Definition of an agent's role."""
    name: str
    title: str
    responsibilities: str
    expertise: str


class ResearchTeamMember:
    """
    A member of the research team.

    UNDER THE HOOD:
    Each team member is an LLM call with a specific role prompt.
    The "expertise" comes from prompt engineering, not different models.
    """

    def __init__(self, role: AgentRole, client: OllamaClient):
        self.role = role
        self.client = client

    def execute(self, task: str, memory: TeamMemory, context_sections: List[str] = None) -> str:
        """Execute this agent's task."""

        context = memory.to_context(context_sections)

        system_prompt = f"""You are {self.role.title}, a member of a research team.

YOUR NAME: {self.role.name}
YOUR ROLE: {self.role.title}
YOUR RESPONSIBILITIES: {self.role.responsibilities}
YOUR EXPERTISE: {self.role.expertise}

IMPORTANT: Focus ONLY on your specific responsibilities. Do not do other team members' work.
Be thorough and professional in your area of expertise."""

        prompt = f"""{context}

YOUR CURRENT TASK:
{task}

Provide your professional output."""

        response = self.client.messages.create(
            model="claude-sonnet-4-20250514",
            max_tokens=1500,
            system=system_prompt,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.content[0].text


# =============================================================================
# THE RESEARCH TEAM - Complete Implementation
# =============================================================================

class ResearchTeam:
    """
    A complete research team with manager and specialists.

    UNDER THE HOOD - What's Really Happening:
    1. Manager LLM call creates a research plan
    2. Researcher LLM calls gather information
    3. Analyst LLM call synthesizes findings
    4. Critic LLM call identifies weaknesses
    5. Writer LLM call creates final report

    ALL CALLS GO TO THE SAME CLAUDE MODEL!
    The "team" is structured prompting with information passing.
    """

    def __init__(self, client: OllamaClient):
        self.client = client
        self.memory = TeamMemory()

        # Define team roles
        self.manager = ResearchTeamMember(
            AgentRole(
                name="Project Lead",
                title="Senior Research Manager",
                responsibilities="Plan research approach, coordinate team, ensure quality",
                expertise="Project management, research methodology, team coordination"
            ),
            client
        )

        self.researcher = ResearchTeamMember(
            AgentRole(
                name="Research Specialist",
                title="Senior Research Analyst",
                responsibilities="Gather facts, statistics, and evidence",
                expertise="Data collection, source evaluation, fact-finding"
            ),
            client
        )

        self.analyst = ResearchTeamMember(
            AgentRole(
                name="Data Analyst",
                title="Senior Data Analyst",
                responsibilities="Analyze research findings, identify patterns",
                expertise="Pattern recognition, data interpretation, insight extraction"
            ),
            client
        )

        self.critic = ResearchTeamMember(
            AgentRole(
                name="Quality Reviewer",
                title="Research Quality Specialist",
                responsibilities="Review work for gaps, biases, and weaknesses",
                expertise="Critical analysis, bias detection, quality assurance"
            ),
            client
        )

        self.writer = ResearchTeamMember(
            AgentRole(
                name="Content Specialist",
                title="Technical Writer",
                responsibilities="Create clear, engaging final reports",
                expertise="Technical writing, communication, synthesis"
            ),
            client
        )

    def run(self, task: str) -> Dict:
        """
        Run the complete research workflow.

        THE WORKFLOW:
        1. PLANNING: Manager creates research plan
        2. RESEARCH: Researcher gathers information
        3. ANALYSIS: Analyst identifies patterns
        4. CRITIQUE: Critic reviews for weaknesses
        5. WRITING: Writer creates final report

        Each step builds on the previous, with shared memory
        accumulating all the team's work.
        """

        self.memory.task = task
        results = {
            "task": task,
            "phases": [],
            "final_output": "",
            "metrics": {
                "total_time_seconds": 0,
                "api_calls": 0
            }
        }

        total_start = time.time()

        # =================================================================
        # PHASE 1: PLANNING
        # =================================================================
        print("\n" + "="*60)
        print("📋 PHASE 1: PLANNING (Manager)")
        print("="*60)

        start = time.time()
        plan = self.manager.execute(
            """Create a research plan for the given task.
            Identify 2-3 key research areas to investigate.
            Keep the plan focused and actionable.""",
            self.memory,
            context_sections=["task"]
        )
        elapsed = time.time() - start

        self.memory.research_plan = plan
        results["phases"].append({
            "phase": "planning",
            "agent": "Manager",
            "time_seconds": elapsed,
            "output_preview": plan[:200]
        })
        results["metrics"]["api_calls"] += 1

        print(f"   Completed in {elapsed:.1f}s")
        print(f"   Plan preview: {plan[:150]}...")

        # =================================================================
        # PHASE 2: RESEARCH
        # =================================================================
        print("\n" + "="*60)
        print("🔬 PHASE 2: RESEARCH (Researcher)")
        print("="*60)

        # Research Area 1: Factual findings
        start = time.time()
        findings1 = self.researcher.execute(
            """Based on the research plan, gather key facts and statistics
            for the first research area. Provide specific data points.""",
            self.memory,
            context_sections=["task", "plan"]
        )
        elapsed = time.time() - start

        self.memory.research_findings["factual_data"] = findings1
        results["phases"].append({
            "phase": "research_facts",
            "agent": "Researcher",
            "time_seconds": elapsed
        })
        results["metrics"]["api_calls"] += 1

        print(f"   Factual research completed in {elapsed:.1f}s")

        # Research Area 2: Expert perspectives
        start = time.time()
        findings2 = self.researcher.execute(
            """Based on the research plan, identify expert opinions
            and different perspectives on the topic.""",
            self.memory,
            context_sections=["task", "plan"]
        )
        elapsed = time.time() - start

        self.memory.research_findings["expert_perspectives"] = findings2
        results["phases"].append({
            "phase": "research_perspectives",
            "agent": "Researcher",
            "time_seconds": elapsed
        })
        results["metrics"]["api_calls"] += 1

        print(f"   Expert perspectives research completed in {elapsed:.1f}s")

        # =================================================================
        # PHASE 3: ANALYSIS
        # =================================================================
        print("\n" + "="*60)
        print("📊 PHASE 3: ANALYSIS (Analyst)")
        print("="*60)

        start = time.time()
        analysis = self.analyst.execute(
            """Analyze all research findings. Identify:
            1. Key patterns and trends
            2. Points of agreement and disagreement
            3. Main implications
            Provide a structured analysis.""",
            self.memory,
            context_sections=["task", "findings"]
        )
        elapsed = time.time() - start

        self.memory.analysis = analysis
        results["phases"].append({
            "phase": "analysis",
            "agent": "Analyst",
            "time_seconds": elapsed,
            "output_preview": analysis[:200]
        })
        results["metrics"]["api_calls"] += 1

        print(f"   Analysis completed in {elapsed:.1f}s")
        print(f"   Analysis preview: {analysis[:150]}...")

        # =================================================================
        # PHASE 4: CRITIQUE
        # =================================================================
        print("\n" + "="*60)
        print("🔍 PHASE 4: QUALITY REVIEW (Critic)")
        print("="*60)

        start = time.time()
        critique = self.critic.execute(
            """Review the research and analysis for:
            1. Gaps in coverage
            2. Potential biases
            3. Weak arguments or unsupported claims
            4. Alternative viewpoints that were missed
            Provide constructive feedback.""",
            self.memory,
            context_sections=["task", "findings", "analysis"]
        )
        elapsed = time.time() - start

        self.memory.critique = critique
        results["phases"].append({
            "phase": "critique",
            "agent": "Critic",
            "time_seconds": elapsed,
            "output_preview": critique[:200]
        })
        results["metrics"]["api_calls"] += 1

        print(f"   Quality review completed in {elapsed:.1f}s")
        print(f"   Critique preview: {critique[:150]}...")

        # =================================================================
        # PHASE 5: FINAL REPORT
        # =================================================================
        print("\n" + "="*60)
        print("✍️ PHASE 5: FINAL REPORT (Writer)")
        print("="*60)

        start = time.time()
        report = self.writer.execute(
            """Create the final research report incorporating:
            - Research findings
            - Analysis insights
            - Addressing the critique's concerns

            Structure:
            1. Executive Summary (2-3 sentences)
            2. Key Findings (3-4 bullet points)
            3. Analysis (1-2 paragraphs)
            4. Conclusions and Recommendations (1 paragraph)

            Write for a general professional audience.""",
            self.memory,
            context_sections=["all"]
        )
        elapsed = time.time() - start

        self.memory.final_report = report
        results["phases"].append({
            "phase": "writing",
            "agent": "Writer",
            "time_seconds": elapsed
        })
        results["metrics"]["api_calls"] += 1

        print(f"   Final report completed in {elapsed:.1f}s")

        # =================================================================
        # FINALIZE
        # =================================================================
        total_time = time.time() - total_start
        results["metrics"]["total_time_seconds"] = total_time
        results["final_output"] = report
        results["all_outputs"] = {
            "plan": self.memory.research_plan,
            "research_findings": self.memory.research_findings,
            "analysis": self.memory.analysis,
            "critique": self.memory.critique,
            "final_report": self.memory.final_report
        }

        return results


def demonstrate_research_team():
    """Demonstrate the complete research team."""

    print("="*60)
    print("RESEARCH TEAM: A Complete Multi-Agent System")
    print("="*60)

    print("""
    ┌─────────────────────────────────────────────────────────────┐
    │              THE RESEARCH TEAM WORKFLOW                     │
    │                                                             │
    │    ┌──────────┐                                            │
    │    │ MANAGER  │ ──────▶ Creates research plan              │
    │    └────┬─────┘                                            │
    │         │                                                   │
    │         ▼                                                   │
    │    ┌──────────┐                                            │
    │    │RESEARCHER│ ──────▶ Gathers facts & perspectives       │
    │    └────┬─────┘                                            │
    │         │                                                   │
    │         ▼                                                   │
    │    ┌──────────┐                                            │
    │    │ ANALYST  │ ──────▶ Identifies patterns & insights     │
    │    └────┬─────┘                                            │
    │         │                                                   │
    │         ▼                                                   │
    │    ┌──────────┐                                            │
    │    │  CRITIC  │ ──────▶ Reviews for gaps & biases          │
    │    └────┬─────┘                                            │
    │         │                                                   │
    │         ▼                                                   │
    │    ┌──────────┐                                            │
    │    │  WRITER  │ ──────▶ Creates final report               │
    │    └──────────┘                                            │
    │                                                             │
    │    REMEMBER: This is all ONE Claude model!                 │
    │    Each "agent" is a different prompt + accumulated context │
    └─────────────────────────────────────────────────────────────┘
    """)

    client = get_client()

    task = """Research the future of work in the age of artificial intelligence.
    Focus on:
    - How AI will change job markets
    - Skills that will be most valuable
    - Potential challenges and opportunities
    Provide actionable insights for professionals."""

    print(f"\nTask: {task[:100]}...")

    # Run research team
    team = ResearchTeam(client)
    result = team.run(task)

    # Summary
    print("\n" + "="*60)
    print("RESEARCH TEAM: Summary")
    print("="*60)

    print(f"""
WHAT HAPPENED:
1. Manager created a focused research plan
2. Researcher gathered facts and expert perspectives (2 research passes)
3. Analyst identified patterns and implications
4. Critic reviewed for gaps and biases
5. Writer synthesized everything into a final report

STATISTICS:
- Total API calls: {result['metrics']['api_calls']}
- Total time: {result['metrics']['total_time_seconds']:.1f}s
- Phases completed: {len(result['phases'])}

THIS IS WHAT PRODUCTION SYSTEMS DO:
This workflow is essentially what CrewAI, AutoGen, and other
multi-agent frameworks provide - just with different abstractions.

UNDER THE HOOD:
- 6 LLM calls to the same Claude model
- Each call has a different role prompt
- Shared memory accumulates all outputs
- Later agents see all previous work

THE KEY INSIGHT:
"Multi-agent" is really "multi-prompt with context accumulation."
Understanding this lets you:
1. Debug effectively (check which prompt went wrong)
2. Optimize (reduce unnecessary agents)
3. Build your own systems without heavy frameworks
""")

    # Show final output
    print("\n" + "="*60)
    print("FINAL REPORT:")
    print("="*60)
    print(result["final_output"])

    # Save results
    results_dir = os.path.dirname(os.path.abspath(__file__))
    results_path = os.path.join(results_dir, "..", "results", "research_team_results.json")

    with open(results_path, "w") as f:
        json.dump(result, f, indent=2, default=str)

    print(f"\n\nResults saved to results/research_team_results.json")

    return result


if __name__ == "__main__":
    demonstrate_research_team()