"""
Failure Case Studies: Learn From What Went Wrong

WHY THIS EXISTS:
Every production AI failure has a pattern. Learning from case studies
is cheaper than experiencing failures yourself. These 5 scenarios are
composites of real-world failure patterns.

THE PATTERN:
For each case study:
1. What was built
2. What went wrong
3. Root cause analysis
4. What should have been done differently
5. The reusable lesson

RUN THIS:
    python3 case_studies.py

OBSERVE:
- How failures cluster into a few root cause categories
- How over-engineering is the most common root cause
- How every failure teaches a decision framework lesson
"""

from pathlib import Path
import sys
import json
from dataclasses import dataclass, asdict
from typing import List

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.append(str(ROOT))


# ============================================================
# CASE STUDY DEFINITIONS
# ============================================================

@dataclass
class CaseStudy:
    title: str
    what_was_built: str
    what_went_wrong: str
    symptoms: List[str]
    root_cause: str
    root_cause_category: str
    what_should_have_been_done: str
    lesson: str
    complexity_rung_used: int
    complexity_rung_needed: int


CASE_STUDIES = [
    CaseStudy(
        title="The Over-Engineered FAQ Bot",
        what_was_built=(
            "A multi-agent system with 4 specialized agents (classifier, retriever, "
            "synthesizer, quality-checker) to answer frequently asked questions."
        ),
        what_went_wrong=(
            "System was slow (8-15 seconds per response), expensive ($0.50/query), "
            "and frequently gave wrong answers because agents disagreed."
        ),
        symptoms=[
            "P95 latency > 10 seconds",
            "Cost 50x higher than budget",
            "20% of responses were contradictory",
            "Debugging required tracing across 4 agent logs",
        ],
        root_cause=(
            "The FAQ had only 50 questions. All answers could have been embedded in "
            "a simple RAG system or even a few-shot prompt. Multi-agent orchestration "
            "added coordination overhead with zero benefit."
        ),
        root_cause_category="over_engineering",
        what_should_have_been_done=(
            "Start with a few-shot prompt containing all 50 Q&A pairs. "
            "Only upgrade to RAG when the FAQ grew beyond prompt context limits."
        ),
        lesson="Don't build a factory when you need a lemonade stand.",
        complexity_rung_used=6,  # Multi-agent
        complexity_rung_needed=2,  # Few-shot prompt
    ),
    CaseStudy(
        title="The Hallucinating Medical Assistant",
        what_was_built=(
            "A medical Q&A agent using prompt engineering only. "
            "No RAG, no tools, no guardrails."
        ),
        what_went_wrong=(
            "The model confidently provided incorrect medical information, "
            "including wrong drug interactions. A patient reported following "
            "the advice and experiencing side effects."
        ),
        symptoms=[
            "Confident but wrong answers about medications",
            "No citation of sources",
            "No disclaimers or uncertainty indicators",
            "No human review process",
        ],
        root_cause=(
            "Medical knowledge requires grounding in verified sources. "
            "The base model's training data was insufficient and potentially outdated. "
            "No retrieval system to check against authoritative databases. "
            "No safety guardrails to flag medical advice for human review."
        ),
        root_cause_category="under_engineering",
        what_should_have_been_done=(
            "Use RAG with verified medical databases. Add mandatory disclaimers. "
            "Route all medical advice through human review. Add confidence scoring "
            "to flag uncertain responses."
        ),
        lesson="In high-stakes domains, under-engineering is as dangerous as over-engineering.",
        complexity_rung_used=1,  # Direct prompt
        complexity_rung_needed=3,  # RAG with safety layer
    ),
    CaseStudy(
        title="The Context Window Catastrophe",
        what_was_built=(
            "A document analysis agent that processed legal contracts by loading "
            "entire documents into the prompt context."
        ),
        what_went_wrong=(
            "Worked perfectly on short contracts (5-10 pages). Failed silently on "
            "longer contracts (50+ pages) — the model simply ignored information "
            "that fell outside its context window."
        ),
        symptoms=[
            "Worked on test data, failed in production",
            "Missing clauses in summaries",
            "Incorrect cross-references between sections",
            "No error messages (silent failure)",
        ],
        root_cause=(
            "No context engineering. The team assumed 'bigger context = better' "
            "without testing at production document sizes. No chunking strategy, "
            "no summarization pipeline, no context budgeting."
        ),
        root_cause_category="missing_evals",
        what_should_have_been_done=(
            "Test with production-sized documents from day 1. Implement chunking + "
            "summarization pipeline (Phase 9 context engineering). Add eval cases "
            "that specifically test long-document handling."
        ),
        lesson="Always test with production-scale data. Demos lie.",
        complexity_rung_used=1,  # Direct prompt
        complexity_rung_needed=3,  # RAG with chunking
    ),
    CaseStudy(
        title="The Runaway Agent Loop",
        what_was_built=(
            "A customer service agent with tools for database lookup, "
            "ticket creation, and email sending."
        ),
        what_went_wrong=(
            "The agent entered an infinite loop: it would look up a customer, "
            "not find what it needed, try a slightly different query, fail again, "
            "and repeat indefinitely. One incident ran up $200 in API costs "
            "before being caught."
        ),
        symptoms=[
            "Occasional extremely high latency (> 5 minutes)",
            "Sporadic cost spikes",
            "Duplicate tool calls in logs",
            "Agent never returning a final answer",
        ],
        root_cause=(
            "No loop limits. No cost caps. No timeout. The agent loop had no "
            "maximum iteration count, and the self-reflection mechanism kept "
            "generating new strategies that all failed the same way."
        ),
        root_cause_category="missing_guardrails",
        what_should_have_been_done=(
            "Max loop iterations (5-10). Per-request cost cap. Timeout. "
            "Circuit breaker for repeated tool failures. Escalation to human "
            "after 3 failed attempts."
        ),
        lesson="Agents need guardrails. Loops need limits. Always.",
        complexity_rung_used=4,  # Agent
        complexity_rung_needed=4,  # Agent (correct rung, missing guardrails)
    ),
    CaseStudy(
        title="The Fine-Tuning Fiasco",
        what_was_built=(
            "A fine-tuned model for generating marketing copy in the company's "
            "brand voice. Trained on 500 examples of past marketing content."
        ),
        what_went_wrong=(
            "The model learned the brand voice perfectly but forgot how to do "
            "general reasoning. It would write marketing copy for any topic, "
            "even when asked a factual question. It also started reproducing "
            "copyrighted slogans from the training data."
        ),
        symptoms=[
            "Model responds to all queries with marketing copy",
            "Can't answer simple factual questions anymore",
            "Reproduces exact training examples (memorization)",
            "Brand voice is correct but content is nonsensical",
        ],
        root_cause=(
            "Catastrophic forgetting: fine-tuning on a narrow dataset caused the "
            "model to lose general capabilities. Small dataset (500 examples) led "
            "to overfitting and memorization. No eval suite to detect regression."
        ),
        root_cause_category="wrong_approach",
        what_should_have_been_done=(
            "Use few-shot prompting with 3-5 brand voice examples. "
            "The task was about style, not knowledge — prompting handles this. "
            "If fine-tuning was truly needed: use LoRA (not full fine-tune), "
            "larger dataset, and eval for general capability retention."
        ),
        lesson="Fine-tuning is a scalpel, not a sledgehammer. Most style problems are prompt problems.",
        complexity_rung_used=5,  # Fine-tuning
        complexity_rung_needed=2,  # Few-shot prompting
    ),
]


def analyze_patterns(cases: list) -> dict:
    """Find patterns across case studies."""
    categories = {}
    rung_mismatches = []

    for case in cases:
        cat = case.root_cause_category
        categories[cat] = categories.get(cat, 0) + 1
        rung_mismatches.append({
            "title": case.title,
            "used": case.complexity_rung_used,
            "needed": case.complexity_rung_needed,
            "delta": case.complexity_rung_used - case.complexity_rung_needed,
        })

    over_engineered = sum(1 for r in rung_mismatches if r["delta"] > 0)
    under_engineered = sum(1 for r in rung_mismatches if r["delta"] < 0)

    return {
        "root_cause_distribution": categories,
        "complexity_mismatches": rung_mismatches,
        "over_engineered_count": over_engineered,
        "under_engineered_count": under_engineered,
    }


def demonstrate_case_studies():
    """Present all case studies with analysis."""
    print("=" * 60)
    print("FAILURE POST-MORTEMS: 5 Case Studies")
    print("=" * 60)
    print()

    all_results = []

    for i, case in enumerate(CASE_STUDIES, 1):
        print(f"{'━'*60}")
        print(f"CASE {i}: {case.title}")
        print(f"{'━'*60}")
        print()
        print(f"  WHAT WAS BUILT:")
        print(f"    {case.what_was_built}")
        print()
        print(f"  WHAT WENT WRONG:")
        print(f"    {case.what_went_wrong}")
        print()
        print(f"  SYMPTOMS:")
        for s in case.symptoms:
            print(f"    ⚠️  {s}")
        print()
        print(f"  ROOT CAUSE ({case.root_cause_category.replace('_', ' ').upper()}):")
        print(f"    {case.root_cause}")
        print()
        print(f"  WHAT SHOULD HAVE BEEN DONE:")
        print(f"    {case.what_should_have_been_done}")
        print()
        rung_delta = case.complexity_rung_used - case.complexity_rung_needed
        if rung_delta > 0:
            print(f"  COMPLEXITY: Used Rung {case.complexity_rung_used}, needed Rung {case.complexity_rung_needed}")
            print(f"    → Over-engineered by {rung_delta} rungs")
        elif rung_delta < 0:
            print(f"  COMPLEXITY: Used Rung {case.complexity_rung_used}, needed Rung {case.complexity_rung_needed}")
            print(f"    → Under-engineered by {abs(rung_delta)} rungs")
        else:
            print(f"  COMPLEXITY: Correct rung ({case.complexity_rung_used}), but missing guardrails")
        print()
        print(f"  💡 LESSON: {case.lesson}")
        print()

        all_results.append(asdict(case))

    # Pattern analysis
    patterns = analyze_patterns(CASE_STUDIES)
    print("=" * 60)
    print("PATTERNS ACROSS ALL FAILURES")
    print("=" * 60)
    print()
    print("  Root Cause Distribution:")
    for cat, count in patterns["root_cause_distribution"].items():
        print(f"    {cat.replace('_', ' ').title():30s} {'█' * (count * 5)} ({count})")
    print()
    print(f"  Over-engineered: {patterns['over_engineered_count']}/{len(CASE_STUDIES)}")
    print(f"  Under-engineered: {patterns['under_engineered_count']}/{len(CASE_STUDIES)}")
    print()
    print("  THE META-LESSON:")
    print("    Over-engineering and under-engineering are equally dangerous.")
    print("    The fix is the same: use the Complexity Ladder systematically.")
    print("    Start simple. Climb only when the current rung fails.")
    print("    Add guardrails at every rung.")

    output = {"case_studies": all_results, "patterns": patterns}
    Path("results").mkdir(exist_ok=True)
    with open("results/case_studies_results.json", "w") as f:
        json.dump(output, f, indent=2)
    print("\nResults saved to results/case_studies_results.json")


if __name__ == "__main__":
    demonstrate_case_studies()
