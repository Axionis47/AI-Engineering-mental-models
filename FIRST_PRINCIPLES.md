# First Principles of Agentic Systems

This repo is built on first principles. Every layer is explained as a system, not a magic trick.

---

## Principle 1: LLMs Predict Tokens

An LLM is a **next‑token predictor**. Everything else is structure around that engine:

- prompts define the problem
- tools ground the response
- memory shapes context
- evals measure behavior

---

## Principle 2: An Agent Is a Loop

```
Observe → Decide → Act → Reflect → Evaluate
```

If it doesn’t loop, it’s not an agent — it’s a single model call.

---

## Principle 3: Context Is the Model’s World

If the model never sees it, it might as well not exist.
Context engineering is the art of **deciding what matters**.

---

## Principle 4: Production Is a System

In production you need:
- reliability (retries, timeouts)
- observability (logs, traces)
- cost control (routing, caching)
- safety (guards, redaction)
- evals (quality checks)

---

## Principle 5: LLMOps Is the Lifecycle

LLMOps is how you keep the system stable over time:

```
Ship → Monitor → Evaluate → Learn → Update
```

Without this, systems drift and regress.

---

## Principle 6: Safety Is a Constraint, Not a Feature

Safety is not bolted on after deployment. It shapes every prompt, every tool permission, every output filter. Build with safety as a design constraint from day one.

---

## Principle 7: Choose the Simplest Architecture That Works

Prompting before RAG. RAG before fine‑tuning. Single agent before multi‑agent. Each layer of complexity must justify its cost. The best system is the simplest one that solves the problem.
