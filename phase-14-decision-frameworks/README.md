# Phase 14: Decision Frameworks — "What Should You Actually Build?"

> **Key Insight**: The best system is the simplest one that solves the problem. Most failures come from choosing the wrong architecture, not implementing the wrong code.

## The Story

You now have a full toolkit: prompting, RAG, tool use, planning, multi-agent, multimodal, evals, production engineering, context engineering. You could build anything.

That is exactly the problem.

The hardest question in AI engineering is not "how do I build X?" — it is "should I build X at all?" Every layer of complexity (RAG, agents, multi-agent, fine-tuning) adds cost, latency, failure modes, and maintenance burden. The best engineers are not the ones who build the most sophisticated systems. They are the ones who build the *simplest system that solves the problem*.

This phase gives you the decision frameworks to make those choices systematically.

### The Narrative Arc

```
Module 1: "Which approach fits my problem?"         → Approach Selection
    ↓
Module 2: "What architecture do I need?"            → Architecture Selection
    ↓
Module 3: "What will this actually cost?"           → Cost Modeling
    ↓
Module 4: "What can go wrong?"                      → Failure Post-Mortems
    ↓
Module 5: "How do I make the final call?"           → Decision Playbook
```

```mermaid
graph TD
    A[New Problem] --> B{Needs AI?}
    B -->|No| C[Rule-Based Solution]
    B -->|Yes| D{Needs Custom Knowledge?}
    D -->|No| E[Prompt Engineering]
    D -->|Yes| F{Knowledge Changes Often?}
    F -->|Yes| G[RAG]
    F -->|No| H{Need Specialized Behavior?}
    H -->|Yes| I[Fine-Tuning]
    H -->|No| G
    G --> J{Multi-Step Task?}
    J -->|No| K[Single LLM Call]
    J -->|Yes| L{Needs Tools?}
    L -->|Yes| M[Agent with Tools]
    L -->|No| N[Chain of Thought]

    style A fill:#e1f5fe
    style C fill:#c8e6c9
    style E fill:#c8e6c9
    style G fill:#c8e6c9
    style I fill:#c8e6c9
    style K fill:#c8e6c9
    style M fill:#c8e6c9
    style N fill:#c8e6c9
```

## What You'll Build

| Module | What You'll Learn | The "Aha!" Moment |
|--------|-------------------|-------------------|
| **01-Approach Selection** | RAG vs fine-tuning vs prompting | "80% of problems are solved by better prompts alone" |
| **02-Architecture Selection** | Single agent vs multi-agent vs no agent | "Adding agents made it slower AND less accurate" |
| **03-Cost Modeling** | Total cost of ownership for AI systems | "The LLM call is 10% of the real cost" |
| **04-Failure Post-Mortems** | Learn from real failure patterns | "Every post-mortem ends with 'we should have kept it simpler'" |
| **05-Decision Playbook** | Systematic decision-making process | "A 5-minute checklist saved us 3 months of wrong architecture" |

---

## Module 1: Approach Selection

### Why This Matters

The three main approaches to adding intelligence — prompt engineering, RAG, and fine-tuning — are not a hierarchy. They are tools for different problems. Choosing wrong wastes months.

```mermaid
graph LR
    subgraph "Prompt Engineering"
        A1[Fast to try] --> A2[No infra needed]
        A2 --> A3[Limited by model knowledge]
    end

    subgraph "RAG"
        B1[Custom knowledge] --> B2[Real-time data]
        B2 --> B3[Needs vector store infra]
    end

    subgraph "Fine-Tuning"
        C1[Custom behavior] --> C2[Domain expertise]
        C2 --> C3[Needs training pipeline]
    end
```

### The Decision Matrix

| Factor | Prompting | RAG | Fine-Tuning |
|--------|-----------|-----|-------------|
| **Setup time** | Minutes | Days | Weeks |
| **Custom knowledge** | No | Yes | Baked in |
| **Stays current** | No | Yes | No (needs retraining) |
| **Custom behavior** | Limited | No | Yes |
| **Cost per call** | Low | Medium | Low (after training) |
| **Maintenance** | Low | Medium | High |

### Files

- `approach_selector.py` — Interactive: describe your problem, get a recommended approach
- `rag_vs_finetune_vs_prompt.py` — Same task solved 3 ways with cost/quality/latency comparison
- `complexity_ladder.py` — When to upgrade from one approach to the next
- `results/approach_comparison.md` — Analysis with concrete numbers

---

## Module 2: Architecture Selection

### Why This Matters

"Should I use an agent?" is the wrong question. The right question is: "Does my problem require a loop?" If the answer is no, an agent adds complexity for no benefit.

```mermaid
graph TD
    A[Task] --> B{Single step?}
    B -->|Yes| C[Direct LLM Call]
    B -->|No| D{Fixed steps?}
    D -->|Yes| E[Pipeline / Chain]
    D -->|No| F{Needs tools?}
    F -->|No| G[CoT / Reasoning]
    F -->|Yes| H{How many tools?}
    H -->|Few| I[Single Agent]
    H -->|Many + specialized| J{Independent subtasks?}
    J -->|Yes| K[Parallel Agents]
    J -->|No| L[Orchestrator Agent]

    style C fill:#c8e6c9
    style E fill:#c8e6c9
    style G fill:#c8e6c9
    style I fill:#c8e6c9
    style K fill:#fff9c4
    style L fill:#ffcdd2
```

### The Complexity Tax

| Architecture | Latency | Cost | Failure Rate | Debug Time |
|-------------|---------|------|-------------|------------|
| **Direct call** | 1x | 1x | Low | Minutes |
| **Chain** | 2-3x | 2-3x | Low | Hours |
| **Single agent** | 3-5x | 3-5x | Medium | Hours |
| **Multi-agent** | 5-20x | 5-20x | High | Days |

### Files

- `architecture_advisor.py` — Input your constraints, get an architecture recommendation
- `single_vs_multi_deep.py` — Same problem, single vs multi-agent with detailed metrics
- `when_no_agent.py` — Cases where a simple API call beats an agent
- `results/architecture_tradeoffs.md` — Comparison data and analysis

---

## Module 3: Cost Modeling

### Why This Matters

"LLM calls are cheap" is a dangerous illusion. The LLM call might cost $0.01, but the retry costs $0.03, the human review costs $2.00, and the wrong answer costs $200.

```mermaid
graph TD
    subgraph "Visible Cost"
        A[LLM API Call: $0.01]
    end

    subgraph "Hidden Costs"
        B[Retries: $0.03]
        C[Tool Calls: $0.05]
        D[Embedding: $0.02]
        E[Vector Store: $0.01]
        F[Human Review: $2.00]
        G[Error Recovery: $5.00]
    end

    A --> H[Total Real Cost: $7.12]
    B --> H
    C --> H
    D --> H
    E --> H
    F --> H
    G --> H

    style A fill:#c8e6c9
    style H fill:#ffcdd2
```

### Files

- `naive_cost.py` — The "$0.01 per call" illusion (see what's missing)
- `total_cost_model.py` — Full cost: tokens + latency + retries + infra + human review
- `cost_simulator.py` — Simulate costs at 1K, 10K, 100K call scales
- `results/cost_projections.md` — Cost breakdown analysis

---

## Module 4: Failure Post-Mortems

### Why This Matters

Every production AI failure has a pattern. Learning from them is cheaper than experiencing them yourself.

```mermaid
graph TD
    A[Failure Observed] --> B[Identify Symptoms]
    B --> C[Trace Root Cause]
    C --> D{Architecture Problem?}
    D -->|Yes| E[Simplify Architecture]
    D -->|No| F{Data Problem?}
    F -->|Yes| G[Fix Data Pipeline]
    F -->|No| H{Eval Problem?}
    H -->|Yes| I[Add Missing Evals]
    H -->|No| J[Investigate Deeper]

    style A fill:#ffcdd2
    style E fill:#c8e6c9
    style G fill:#c8e6c9
    style I fill:#c8e6c9
```

### Files

- `case_studies.py` — 5 realistic failure scenarios with root cause analysis
- `root_cause_analyzer.py` — Given symptoms, identify likely root cause
- `post_mortem_template.py` — Generate structured post-mortem documents
- `results/lessons_learned.md` — Patterns across failure post-mortems

---

## Module 5: Decision Playbook

### Why This Matters

A systematic process beats ad-hoc decisions. This module gives you a repeatable checklist for choosing your architecture.

### Files

- `decision_tree.py` — Interactive decision tree that asks questions and recommends a system design
- `checklist_generator.py` — Generate a project-specific implementation checklist
- `risk_assessment.py` — Identify risks given your architecture choices
- `results/decision_playbook.md` — The complete decision process documented

---

## Running This Phase

```bash
cd phase-14-decision-frameworks

# Module 1: Which approach?
python3 01-approach-selection/approach_selector.py
python3 01-approach-selection/rag_vs_finetune_vs_prompt.py
python3 01-approach-selection/complexity_ladder.py

# Module 2: What architecture?
python3 02-architecture-selection/architecture_advisor.py
python3 02-architecture-selection/single_vs_multi_deep.py
python3 02-architecture-selection/when_no_agent.py

# Module 3: What does it cost?
python3 03-cost-modeling/naive_cost.py
python3 03-cost-modeling/total_cost_model.py
python3 03-cost-modeling/cost_simulator.py

# Module 4: What goes wrong?
python3 04-failure-post-mortems/case_studies.py
python3 04-failure-post-mortems/root_cause_analyzer.py

# Module 5: How to decide?
python3 05-decision-playbook/decision_tree.py
python3 05-decision-playbook/checklist_generator.py
```

---

## Key Takeaways

1. **Start simple** — Prompt engineering solves more than you think
2. **Measure before adding complexity** — Every layer must justify its cost
3. **Model the real cost** — LLM calls are the tip of the iceberg
4. **Learn from failures** — Every post-mortem teaches a reusable lesson
5. **Use a checklist** — Systematic decisions beat gut feelings

---

## Phase 14 Summary

By completing this phase, you can now answer:

| Question | Your Answer |
|----------|-------------|
| When should I use RAG vs fine-tuning? | RAG for dynamic knowledge, fine-tuning for behavior change. Default to RAG. |
| When do I need an agent vs a simple chain? | Only when the task requires a decision loop. Fixed-step tasks use chains. |
| How do I estimate the real cost? | Token cost + retries + tools + infra + human review + error recovery |
| What's the #1 cause of AI system failures? | Over-engineering: choosing a complex architecture for a simple problem |
| How do I make architecture decisions? | Follow a systematic checklist: define constraints → select approach → model cost → assess risk |

---

## What's Next?

You now have the frameworks to decide *what* to build. The remaining advanced phases deepen *how* to build it:

- **Phase 10**: Advanced RAG — when your decision framework says "use RAG," build it right
- **Phase 11**: Fine-Tuning — when RAG isn't enough, customize the model itself
- **Phase 12**: Streaming & Async — make your chosen architecture responsive
- **Phase 13**: Safety & Alignment — protect whatever you build

> "A good engineer knows how to build anything. A great engineer knows what not to build."

→ Continue to `../phase-10-advanced-rag/`
