"""
Post-Mortem Template Generator

WHY THIS EXISTS:
A structured post-mortem prevents the same failure from happening twice.
This tool generates a complete post-mortem document from incident details.

THE TEMPLATE:
Every post-mortem answers these questions:
1. What happened? (Timeline)
2. What was the impact? (Blast radius)
3. Why did it happen? (Root cause)
4. Why didn't we catch it? (Detection gap)
5. What do we do now? (Action items)

RUN THIS:
    python3 post_mortem_template.py

OBSERVE:
- How structured format forces thoroughness
- How "why didn't we catch it?" is as important as "why did it happen?"
- How action items map to specific prevention mechanisms
"""

from pathlib import Path
import sys
import json
from dataclasses import dataclass, asdict
from typing import List
from datetime import datetime

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


@dataclass
class PostMortem:
    title: str
    date: str
    severity: str  # P0, P1, P2
    summary: str

    # Timeline
    timeline: List[dict]

    # Impact
    users_affected: int
    duration_minutes: int
    revenue_impact: str
    trust_impact: str

    # Root cause
    root_cause: str
    root_cause_category: str
    contributing_factors: List[str]

    # Detection
    how_detected: str
    detection_gap: str
    time_to_detect_minutes: int

    # Resolution
    how_resolved: str
    time_to_resolve_minutes: int

    # Action items
    action_items: List[dict]

    # Lessons
    lessons: List[str]


EXAMPLE_INCIDENTS = [
    PostMortem(
        title="Agent Loop Cost Overrun",
        date="2024-11-15",
        severity="P1",
        summary="Customer service agent entered infinite loop, consuming $200 in API costs before detection.",
        timeline=[
            {"time": "14:00", "event": "Customer submitted complex multi-part query"},
            {"time": "14:01", "event": "Agent began processing with tool calls"},
            {"time": "14:03", "event": "Agent entered retry loop (tool returning errors)"},
            {"time": "14:15", "event": "Cost threshold alert triggered"},
            {"time": "14:18", "event": "On-call engineer killed the process"},
            {"time": "14:25", "event": "Root cause identified: no max iteration limit"},
            {"time": "14:45", "event": "Hotfix deployed with max_iterations=10"},
        ],
        users_affected=1,
        duration_minutes=45,
        revenue_impact="$200 in wasted API costs",
        trust_impact="Low (single internal user)",
        root_cause="Agent loop had no maximum iteration count. Tool failures triggered infinite retries.",
        root_cause_category="missing_guardrails",
        contributing_factors=[
            "No per-request cost cap",
            "Retry logic didn't have exponential backoff",
            "Cost alerting threshold was too high ($100)",
        ],
        how_detected="Automated cost alert at $100 threshold",
        detection_gap="Alert threshold was $100 — should have been $10 for agent loops",
        time_to_detect_minutes=15,
        how_resolved="Killed process. Deployed hotfix adding max_iterations=10 and per-request cost cap of $5.",
        time_to_resolve_minutes=30,
        action_items=[
            {"action": "Add max_iterations=10 to all agent loops", "owner": "Backend", "deadline": "Done", "prevents": "Infinite loops"},
            {"action": "Add per-request cost cap ($5)", "owner": "Platform", "deadline": "1 week", "prevents": "Cost overruns"},
            {"action": "Lower cost alert threshold to $10", "owner": "SRE", "deadline": "1 day", "prevents": "Late detection"},
            {"action": "Add exponential backoff to tool retries", "owner": "Backend", "deadline": "1 week", "prevents": "Retry storms"},
            {"action": "Add agent loop eval to CI gate", "owner": "ML Eng", "deadline": "2 weeks", "prevents": "Regression"},
        ],
        lessons=[
            "Every loop needs a limit. No exceptions.",
            "Cost alerts should be set for expected behavior, not worst case.",
            "Retry without backoff is just a faster way to burn money.",
        ],
    ),
    PostMortem(
        title="RAG Retrieval Failure on Long Documents",
        date="2024-12-03",
        severity="P2",
        summary="RAG system returned wrong answers for 15% of queries after document corpus update.",
        timeline=[
            {"time": "09:00", "event": "New document batch (500 docs) ingested into vector store"},
            {"time": "10:30", "event": "Support team reports increase in wrong answers"},
            {"time": "11:00", "event": "Investigation started"},
            {"time": "12:00", "event": "Root cause found: new docs had no chunking, embedded as whole"},
            {"time": "13:00", "event": "Re-ingested with proper chunking"},
            {"time": "14:00", "event": "Accuracy restored to baseline"},
        ],
        users_affected=150,
        duration_minutes=300,
        revenue_impact="~$5,000 in support escalations",
        trust_impact="Medium (customers got wrong answers)",
        root_cause="New documents were embedded as whole documents without chunking. Long documents got poor embeddings that didn't match specific queries.",
        root_cause_category="data_pipeline",
        contributing_factors=[
            "No validation on chunk sizes during ingestion",
            "No automated quality check after ingestion",
            "No A/B test of retrieval quality before/after update",
        ],
        how_detected="Support team escalation (manual)",
        detection_gap="No automated retrieval quality monitoring. Should have had golden-set eval after every ingestion.",
        time_to_detect_minutes=90,
        how_resolved="Re-ingested documents with proper sentence-level chunking. Added chunk size validation to pipeline.",
        time_to_resolve_minutes=240,
        action_items=[
            {"action": "Add chunk size validation to ingestion pipeline", "owner": "Data Eng", "deadline": "Done", "prevents": "Oversized chunks"},
            {"action": "Add golden-set eval after every ingestion", "owner": "ML Eng", "deadline": "1 week", "prevents": "Silent quality regression"},
            {"action": "Add retrieval quality dashboard", "owner": "Platform", "deadline": "2 weeks", "prevents": "Late detection"},
            {"action": "A/B test retrieval before promoting new index", "owner": "ML Eng", "deadline": "3 weeks", "prevents": "Bad deployments"},
        ],
        lessons=[
            "Every data pipeline change needs an eval gate.",
            "Silent failures are worse than loud failures.",
            "Monitoring retrieval quality is as important as monitoring uptime.",
        ],
    ),
]


def render_post_mortem(pm: PostMortem) -> str:
    """Render a post-mortem as a formatted string."""
    lines = []
    lines.append(f"{'='*60}")
    lines.append(f"POST-MORTEM: {pm.title}")
    lines.append(f"Date: {pm.date} | Severity: {pm.severity}")
    lines.append(f"{'='*60}")
    lines.append("")
    lines.append(f"SUMMARY: {pm.summary}")
    lines.append("")

    lines.append("TIMELINE:")
    for entry in pm.timeline:
        lines.append(f"  [{entry['time']}] {entry['event']}")
    lines.append("")

    lines.append("IMPACT:")
    lines.append(f"  Users affected: {pm.users_affected}")
    lines.append(f"  Duration: {pm.duration_minutes} minutes")
    lines.append(f"  Revenue impact: {pm.revenue_impact}")
    lines.append(f"  Trust impact: {pm.trust_impact}")
    lines.append("")

    lines.append(f"ROOT CAUSE ({pm.root_cause_category}):")
    lines.append(f"  {pm.root_cause}")
    lines.append("")
    lines.append("  Contributing factors:")
    for cf in pm.contributing_factors:
        lines.append(f"    • {cf}")
    lines.append("")

    lines.append("DETECTION:")
    lines.append(f"  How detected: {pm.how_detected}")
    lines.append(f"  Time to detect: {pm.time_to_detect_minutes} minutes")
    lines.append(f"  Detection gap: {pm.detection_gap}")
    lines.append("")

    lines.append("RESOLUTION:")
    lines.append(f"  {pm.how_resolved}")
    lines.append(f"  Time to resolve: {pm.time_to_resolve_minutes} minutes")
    lines.append("")

    lines.append("ACTION ITEMS:")
    for ai in pm.action_items:
        lines.append(f"  [{ai['deadline']:10s}] {ai['action']}")
        lines.append(f"             Owner: {ai['owner']} | Prevents: {ai['prevents']}")
    lines.append("")

    lines.append("LESSONS LEARNED:")
    for lesson in pm.lessons:
        lines.append(f"  💡 {lesson}")

    return "\n".join(lines)


def demonstrate_post_mortems():
    """Generate and display post-mortem documents."""
    print("=" * 60)
    print("POST-MORTEM TEMPLATE GENERATOR")
    print("=" * 60)
    print()
    print("Every incident should produce a structured post-mortem.")
    print("Here are two examples using our template:")
    print()

    all_results = []

    for pm in EXAMPLE_INCIDENTS:
        rendered = render_post_mortem(pm)
        print(rendered)
        print()
        all_results.append(asdict(pm))

    print("=" * 60)
    print("THE POST-MORTEM CHECKLIST")
    print("=" * 60)
    print("""
Use this checklist for every incident:

  □ Timeline: What happened and when?
  □ Impact: Who was affected and how?
  □ Root cause: Why did it happen?
  □ Contributing factors: What made it worse?
  □ Detection: How was it found? How could we find it faster?
  □ Resolution: How was it fixed? How could we fix it faster?
  □ Action items: What prevents recurrence? (with owners and deadlines)
  □ Lessons: What did we learn that applies beyond this incident?

THE MOST IMPORTANT SECTION:
  "Why didn't we catch it?" (Detection gap)

  If you only fix the root cause, you prevent THIS failure.
  If you fix the detection gap, you catch the NEXT failure faster.
""")

    Path("results").mkdir(exist_ok=True)
    with open("results/post_mortem_results.json", "w") as f:
        json.dump(all_results, f, indent=2)
    print("Results saved to results/post_mortem_results.json")


if __name__ == "__main__":
    demonstrate_post_mortems()
