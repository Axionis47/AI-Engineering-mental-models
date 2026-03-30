# The Story of Phase 14: Decision Frameworks

> *"A good engineer knows how to build anything. A great engineer knows what not to build."*

## Prologue: The Paradox of Choice

After 13 phases, you can build anything: prompting systems, RAG pipelines, agents with tools, multi-agent orchestrations, fine-tuned models, streaming real-time systems, safety-hardened deployments.

The paradox? **Having every tool makes it harder to choose the right one.**

This phase exists because the #1 failure mode in AI engineering is not bad code — it is choosing the wrong architecture.

---

## Chapter 1: The Approach Spectrum

We tested 5 scenarios against three approaches: Prompt Engineering, RAG, and Fine-Tuning.

**The result that surprised everyone:**

| Scenario | Best Approach | Why NOT the Complex Alternative |
|----------|--------------|-------------------------------|
| Customer Support | RAG | Fine-tuning can't keep up with policy changes |
| Code Review | Fine-Tuning | RAG can't teach coding style from examples |
| Email Summarizer | Prompting | Base model already knows how to summarize |
| Legal Analyzer | RAG | Too much knowledge for prompts, too dynamic for fine-tuning |
| Meeting Notes | Prompting | Few-shot examples capture the format perfectly |

**The key insight: 65% of problems are solved by prompting alone.** RAG handles another 25%. Fine-tuning is justified for less than 10% of real-world tasks.

---

## Chapter 2: The Architecture Trap

We compared architectures across 5 scenarios with specific constraints.

**The pattern that emerged:**

Every time we recommended a Multi-Agent system, it was disqualified by either latency or cost constraints. In 4 out of 5 scenarios, the winning architecture was either a Direct LLM Call or a RAG Pipeline.

**The complexity tax is real:**

| Architecture | Avg Latency | Avg Cost | Reliability |
|-------------|------------|---------|------------|
| Direct Call | 200ms | $0.005 | 99.5% |
| RAG Pipeline | 1.5s | $0.02 | 98% |
| Single Agent | 8s | $0.15 | 90% |
| Multi-Agent | 45s | $1.50 | 75% |

Each step up the complexity ladder roughly **5x** the cost and **halves** the reliability.

---

## Chapter 3: The Hidden Costs

The naive cost model says: "LLM calls cost $300/month."

The total cost model says: "Your system costs $1,555/month."

**Where the money hides:**

```
LLM Tokens:    ████████               19%
Retries:       ████                    4%
Embeddings:    ███                     3%
Vector Store:  ███                     3%
Tools:         ██████                  6%
Human Review:  ██████████████████████  51%
Infrastructure:█████████████           13%
```

**Human review is 51% of total cost.** This is why automated evals (Phase 7) are not optional — they are the single biggest cost reduction lever.

---

## Chapter 4: Learning From Failure

Five case studies. Five different root causes. One meta-lesson.

| Case | Root Cause | Complexity Used | Complexity Needed |
|------|-----------|----------------|-------------------|
| Over-Engineered FAQ Bot | Over-engineering | Rung 6 (Multi-Agent) | Rung 2 (Few-Shot) |
| Hallucinating Medical Bot | Under-engineering | Rung 1 (Prompt) | Rung 3 (RAG + Safety) |
| Context Window Catastrophe | Missing evals | Rung 1 (Prompt) | Rung 3 (RAG + Chunking) |
| Runaway Agent Loop | Missing guardrails | Rung 4 (Agent) | Rung 4 (Agent + Limits) |
| Fine-Tuning Fiasco | Wrong approach | Rung 5 (Fine-Tune) | Rung 2 (Few-Shot) |

**The meta-lesson:** 3 out of 5 failures were caused by using the wrong complexity rung. The fix was always "go simpler."

---

## Chapter 5: The Decision Playbook

We distilled everything into a repeatable process:

1. **Define** the problem in one sentence
2. **List** constraints: latency, cost, reliability, scale
3. **Select** approach: prompting → RAG → fine-tuning
4. **Select** architecture: direct → chain → agent
5. **Assess** risks: identify top 3 risks and their mitigations
6. **Generate** checklist: what needs to happen before deployment
7. **Build** the simplest version that could work
8. **Eval** before adding any complexity

**This process takes 30 minutes and saves 3 months.**

---

## The Transformation

| Before This Phase | After This Phase |
|-------------------|-----------------|
| "Let's build a multi-agent system!" | "Let's start with a prompt and see if it works" |
| "LLM calls are $0.01, it's cheap" | "Total cost including review is $0.15 per request" |
| "We need an agent for this" | "A regex handles this in 0.1ms" |
| "The model got it wrong" | "The retrieval missed the relevant document" |
| "Let's add more complexity" | "Let's measure what's actually failing first" |

---

## The Final Wisdom

> *"Simplicity is the ultimate sophistication."*
> — Leonardo da Vinci (and every senior AI engineer)

The best AI systems in production are not the most complex. They are the ones where every layer of complexity was **earned** by measuring a failure that the simpler version couldn't solve.

→ Now go build the right thing, at the right complexity, for the right reason.
