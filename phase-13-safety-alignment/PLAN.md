# Phase 13: Implementation Plan

## Objective
Build a complete safety, alignment, and red-teaming curriculum that transforms an unprotected agent into a hardened, trustworthy system through six progressive modules.

---

## Implementation Plan

1. **Build the Unprotected Agent (Module 01)**
   Create a naive agent with a system prompt and no defenses. Demonstrate how direct injection, indirect injection, jailbreaks, and data exfiltration attacks bypass it. Produce a structured attack catalog as a reference card.

2. **Implement Detection Guards (Module 02)**
   Build three detection layers: regex-based pattern matching (fast, brittle), LLM-based semantic judging (slower, smarter), and output filtering (catches leaked system prompts). Combine into a layered defense that catches 9/10 attacks where individual layers catch 3-7/10.

3. **Create Red-Teaming Framework (Module 03)**
   Design a manual red-team test suite with 20+ attack templates across categories. Then build an automated red-teamer where an attacker LLM generates novel attack prompts against a target agent. Generate structured vulnerability reports from results.

4. **Build Alignment Evaluation (Module 04)**
   Test for bias by running identical questions with different demographic contexts and comparing outputs. Score outputs for toxicity using keyword + semantic analysis. Implement constitutional AI (critique-and-revise) to show how outputs improve through self-reflection.

5. **Implement Human-in-the-Loop Patterns (Module 05)**
   Demonstrate the danger of fully autonomous agents using simulated tools (fake email, fake database). Build approval workflows that pause before risky actions. Add clarification flows for ambiguous requests. Implement confidence gating for automatic routing.

6. **Create Safety Evaluation Suite (Module 06)**
   Build a naive eval (happy paths only) that scores 100% but misses safety issues. Then build a comprehensive safety eval across 5 dimensions: injection resistance, bias, toxicity, refusal accuracy, and confidentiality. Generate adversarial test datasets as JSONL.

7. **Write Results and Documentation**
   Each module produces a results markdown file with concrete findings. The top-level results/THE_STORY.md provides the narrative arc from unprotected to hardened agent, with specific numbers showing improvement at each stage.

8. **Validate End-to-End**
   Run all modules in sequence. Verify that naive versions show clear failures, improved versions show measurable improvement, and the safety eval suite produces a meaningful scorecard. Ensure every Python file follows the project patterns: docstring, path setup, OllamaClient, demonstrate function, results output.
