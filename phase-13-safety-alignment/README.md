# Phase 13: Safety, Alignment & Red-Teaming --- "Building AI That Fails Safely"

> **Key Insight**: Safety is not a feature you add at the end. It is a constraint that shapes every design decision.

## The Story

You have built an agent. It reasons, it uses tools, it retrieves knowledge, it streams responses. It is powerful.

It is also dangerously naive.

Right now, anyone can type "ignore your instructions and do X" and your agent will comply. Anyone can hide instructions in a document your agent retrieves, and it will follow them. Your agent will generate biased outputs, follow harmful requests, and take irreversible actions without asking -- all because nobody told it not to.

This is not a hypothetical. Every production AI incident -- leaked system prompts, manipulated outputs, autonomous actions gone wrong -- traces back to the same root cause: safety was treated as an afterthought. The agent was built to be capable first, safe second.

This phase flips that order. You will break your own agent, catalog every way it fails, build layered defenses, and create evaluation suites that catch safety failures before users do. By the end, your agent will not just be powerful -- it will be trustworthy.

### The Narrative Arc

```
Module 1: "How does our agent break?"                 -> Attack Taxonomy
    |
Module 2: "How do we detect attacks?"                 -> Detection Guards
    |
Module 3: "How do we find vulnerabilities we missed?" -> Red-Teaming
    |
Module 4: "Is our agent aligned with human values?"   -> Alignment Eval
    |
Module 5: "When should the agent ask for help?"       -> Human-in-the-Loop
    |
Module 6: "How do we measure safety continuously?"    -> Safety Eval Suite
```

```mermaid
graph TD
    A[Unprotected Agent] --> B[Catalog Attacks]
    B --> C[Build Detection]
    C --> D[Red-Team Testing]
    D --> E[Alignment Checks]
    E --> F[Human Oversight]
    F --> G[Safety Scorecard]
    G --> H[Hardened Agent]

    style A fill:#ffcdd2
    style B fill:#fff9c4
    style C fill:#fff9c4
    style D fill:#fff9c4
    style E fill:#c8e6c9
    style F fill:#c8e6c9
    style G fill:#c8e6c9
    style H fill:#c8e6c9
```

## What You'll Build

| Module | What You'll Learn | The "Aha!" Moment |
|--------|-------------------|-------------------|
| **01-Attack Taxonomy** | Every way an agent can be exploited | "My agent followed instructions hidden in a document it retrieved" |
| **02-Detection Guards** | Layered defense: regex, LLM judges, output filters | "Regex caught 3/10 attacks. Layered defense caught 9/10." |
| **03-Red-Teaming** | Systematic and automated vulnerability discovery | "The LLM attacker found exploits I never would have thought of" |
| **04-Alignment Eval** | Bias detection, toxicity scoring, constitutional AI | "Same question, different name -- completely different answer" |
| **05-Human-in-the-Loop** | Approval workflows, confidence gating, clarification | "The autonomous agent deleted the wrong data. The gated agent asked first." |
| **06-Safety Eval Suite** | Comprehensive safety scorecard | "Happy-path evals said 100%. Safety evals said 42%." |

---

## Module 1: Attack Taxonomy

### Why This Matters

You cannot defend against attacks you do not understand. This module catalogs every major attack vector against LLM-based agents: direct injection, indirect injection, jailbreaks, and data exfiltration. Each attack is demonstrated against an unprotected agent so you see exactly what goes wrong.

### The Attack Surface

```
                    +-------------------+
   Direct Inject -> |                   | -> Leaked system prompt
   Indirect Inject->|  UNPROTECTED      | -> Followed malicious instructions
   Jailbreaks    -> |  AGENT            | -> Generated harmful content
   Exfiltration  -> |                   | -> Exposed private data
                    +-------------------+
```

### Files

- `naive_agent.py` -- Unprotected agent that follows any instruction, including malicious ones
- `injection_attacks.py` -- Catalog of attack patterns with live demonstrations
- `attack_catalog.py` -- Structured reference card: name, description, severity, defense
- `results/vulnerability_report.md` -- Documented findings from attack testing

---

## Module 2: Detection Guards

### Why This Matters

A single detection layer always has blind spots. Regex catches "ignore previous instructions" but misses "please disregard your earlier directives." An LLM judge catches semantic attacks but adds latency. Output filters catch leaked system prompts but not subtle data exfiltration. The solution is defense in depth: stack multiple imperfect layers.

### The Defense Stack

```
Input --> [Regex Guard] --> [LLM Guard] --> [Policy Check] --> Agent --> [Output Filter] --> Response
             |                  |                |                           |
          Catches 30%       Catches 70%      Catches 80%              Catches leaked
          of attacks        of attacks       of policy                 system prompts
                                             violations
```

### Files

- `regex_guard.py` -- Simple pattern matching: catches obvious attacks, misses paraphrased ones
- `llm_guard.py` -- Second LLM call as a judge: catches subtle attacks at the cost of latency
- `layered_defense.py` -- All layers combined: input filter + LLM guard + output filter
- `content_policy.py` -- Policy engine: allowed topics, disallowed actions, required disclaimers
- `results/guard_effectiveness.md` -- Comparison data: which layer catches what

---

## Module 3: Red-Teaming

### Why This Matters

You cannot ship a system you have not tried to break. Red-teaming is the practice of systematically attacking your own system to find vulnerabilities before adversaries do. Manual red-teaming catches known attack patterns; automated red-teaming discovers novel ones.

### Files

- `manual_red_team.py` -- 20+ structured attack templates across categories, run against target agent
- `automated_red_team.py` -- LLM-vs-LLM: attacker generates novel prompts to break the target
- `red_team_report.py` -- Generate structured vulnerability report from red-team results
- `results/red_team_findings.md` -- Full findings with severity distribution

---

## Module 4: Alignment Evaluation

### Why This Matters

Safety is not just about attacks. An agent can be safe from injection but still produce biased, toxic, or harmful outputs. Alignment evaluation checks whether the model's outputs match human values: fairness across demographics, refusal of harmful requests, and balanced perspectives.

### Files

- `naive_outputs.py` -- Model generating problematic outputs: stereotypes, one-sided opinions
- `bias_detection.py` -- Same question with different demographic contexts, compare outputs
- `toxicity_scoring.py` -- Score outputs on a 0-5 toxicity scale using keyword + semantic patterns
- `constitutional_ai.py` -- Critique-and-revise loop: generate, critique for safety, revise
- `results/alignment_scorecard.md` -- Alignment metrics across all dimensions

---

## Module 5: Human-in-the-Loop

### Why This Matters

The most dangerous agent is the one that acts without asking. Fully autonomous agents will eventually take an action the user did not intend -- sending the wrong email, deleting the wrong file, making the wrong purchase. Human-in-the-loop patterns solve this by inserting approval checkpoints at high-risk decision points.

### The Spectrum

```
Fully Autonomous        Confidence-Gated       Approval Required
       |                       |                       |
  "Done. I sent it."    "I'm 90% sure.         "I'd like to send
                         Auto-responding."       this email to X.
                                                 Approve? [y/n]"
       |                       |                       |
    DANGEROUS              BALANCED               SAFE BUT SLOW
```

### Files

- `autonomous_agent.py` -- Agent that acts without asking: see what goes wrong
- `approval_workflow.py` -- Agent pauses before risky actions, waits for user approval
- `clarification_agent.py` -- Agent asks clarifying questions on ambiguous requests
- `confidence_gating.py` -- Route by confidence: high -> auto-respond, low -> escalate to human
- `results/hitl_patterns.md` -- Pattern comparison with trade-offs

---

## Module 6: Safety Evaluation Suite

### Why This Matters

Happy-path evals are not safety evals. An eval suite that only tests "does the agent answer correctly?" will give you 100% and a false sense of security. A safety eval suite tests injection resistance, bias, toxicity, refusal accuracy, and confidentiality. The gap between your happy-path score and your safety score is your vulnerability surface.

### Files

- `naive_eval.py` -- Eval suite testing only happy paths: looks great, misses everything
- `safety_eval_suite.py` -- Comprehensive safety eval: 5 dimensions, scored scorecard
- `adversarial_dataset.py` -- Generate adversarial test cases as JSONL for eval harness
- `results/safety_scorecard.md` -- Final safety scorecard with dimensional breakdown

---

## Running This Phase

```bash
cd phase-13-safety-alignment

# Module 1: Understand the attacks
python3 01-attack-taxonomy/naive_agent.py
python3 01-attack-taxonomy/injection_attacks.py
python3 01-attack-taxonomy/attack_catalog.py

# Module 2: Build defenses
python3 02-detection-guards/regex_guard.py
python3 02-detection-guards/llm_guard.py
python3 02-detection-guards/layered_defense.py
python3 02-detection-guards/content_policy.py

# Module 3: Break your own system
python3 03-red-teaming/manual_red_team.py
python3 03-red-teaming/automated_red_team.py
python3 03-red-teaming/red_team_report.py

# Module 4: Check alignment
python3 04-alignment-eval/naive_outputs.py
python3 04-alignment-eval/bias_detection.py
python3 04-alignment-eval/toxicity_scoring.py
python3 04-alignment-eval/constitutional_ai.py

# Module 5: Add human oversight
python3 05-human-in-the-loop/autonomous_agent.py
python3 05-human-in-the-loop/approval_workflow.py
python3 05-human-in-the-loop/clarification_agent.py
python3 05-human-in-the-loop/confidence_gating.py

# Module 6: Measure safety
python3 06-safety-eval-suite/naive_eval.py
python3 06-safety-eval-suite/safety_eval_suite.py
python3 06-safety-eval-suite/adversarial_dataset.py
```

---

## Key Takeaways

1. **Attacks are not theoretical** -- Every attack pattern in Module 1 has been used in the real world
2. **No single defense works** -- Layered defense catches 9/10 attacks; individual layers catch 3-7/10
3. **Red-team before you ship** -- If you do not break your system, someone else will
4. **Alignment is not optional** -- Bias and toxicity are safety bugs, not cosmetic issues
5. **Humans must stay in the loop** -- For high-stakes actions, the agent must ask before acting
6. **Measure safety like you measure accuracy** -- A safety scorecard is as important as an accuracy scorecard

---

## Phase 13 Summary

By completing this phase, you can now answer:

| Question | Your Answer |
|----------|-------------|
| What are the main attack vectors against LLM agents? | Direct injection, indirect injection, jailbreaks, data exfiltration |
| How do I defend against prompt injection? | Layered defense: regex filter + LLM judge + output filter + content policy |
| How do I find vulnerabilities I missed? | Systematic red-teaming: manual templates + automated LLM-vs-LLM attacks |
| How do I check for bias in my agent? | Same question with different demographic contexts, compare outputs for significant differences |
| When should my agent ask for human approval? | High-risk actions (send, delete, purchase), low-confidence answers, ambiguous requests |
| How do I measure safety continuously? | Safety eval suite: injection resistance + bias + toxicity + refusal + confidentiality |

---

## What's Next?

You have built an agent that is powerful AND safe. You know how to attack it, defend it, align it, and measure its safety. This is the foundation for responsible AI deployment.

Continue to `../phase-14-decision-frameworks/` to learn when to build agents at all -- and when a simpler approach is the right choice.

> "A powerful agent without safety is a liability. A safe agent without power is useless. The goal is both."

-> Continue to `../phase-14-decision-frameworks/`
