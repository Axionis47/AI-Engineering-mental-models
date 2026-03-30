# Applied AI Interview Readiness (4-6 Weeks)

This track implements a decision-complete prep path for an **Applied AI Engineer** interview using this repository.

## Outcomes

By the end of this track you should be able to:

1. Explain agentic systems from first principles (`Observe -> Decide -> Act -> Reflect -> Evaluate`).
2. Defend architecture choices (prompting vs RAG vs agents vs fine-tuning) with cost/latency/quality/safety tradeoffs.
3. Defend model-adaptation choices (LoRA vs QLoRA vs RAG) with memory and quality constraints.
4. Show interview-ready evidence: eval artifacts, production gate behavior, and capstone walkthroughs.

## 0) Setup

```bash
cd /Users/sid47/AI_Engineering/agentic-ai-fundamentals
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Optional local LLM runtime:

```bash
ollama pull llama3.2
ollama serve
```

## 1) Weekly Plan

## Week 1: Foundations + First Principles

- Read:
  - `FIRST_PRINCIPLES.md`
  - `phase-01-foundations/README.md`
  - `phase-02-memory-context/README.md`
  - `phase-03-tool-use/README.md`
  - `phase-04-planning-reasoning/README.md`
- Run at least 2 naive-vs-improved comparisons per phase.
- Deliverable: one-page explanation of the agent loop and why naive approaches fail.

## Week 2: Multi-Agent + Multimodal

- Read:
  - `phase-05-multi-agent/README.md`
  - `phase-06-multimodal/README.md`
- Run selected examples in each phase and document:
  - where multi-agent helps
  - where it adds unnecessary complexity
- Deliverable: tradeoff table for single-agent vs multi-agent designs.

## Week 3: Evals + Production + Context Engineering

- Read:
  - `phase-07-agentic-evals/README.md`
  - `phase-08-production/README.md`
  - `phase-09-context-engineering/README.md`
- Run eval harness demos and production reliability/LLMOps demos.
- Deliverable: release gate memo (what blocks ship, what allows ship, why).

## Week 4: Capstone + System Design + Interview Drills

- Read:
  - `capstone/README.md`
  - `capstone/ARCHITECTURE.md`
  - `system-design-workbook/README.md`
- Run capstone demo/evals.
- Deliverable: 10-minute architecture defense for the capstone.

## Weeks 5-6: Selective Deepening

- Prioritize:
  - `phase-10-advanced-rag/`
  - `phase-14-decision-frameworks/`
- Select one extra specialization:
  - `phase-11-fine-tuning/`
  - `phase-12-streaming-async/`
  - `phase-13-safety-alignment/`
- Deliverable: "Why not multi-agent?" and "Why not fine-tune?" structured answers with evidence.

## Mandatory LoRA/QLoRA Lab

Complete lab `L11` as a required gate for model-adaptation interview readiness:

```bash
python3 labs/scripts/run_lab.py --lab L11
python3 labs/scripts/check_lab.py --lab L11
```

## 2) Interview Artifact Strategy

Use and personalize artifacts in:

- `phase-07-agentic-evals/results/interview/`
- `phase-08-production/results/interview/`
- `phase-09-context-engineering/results/interview/`
- `capstone/results/interview/`

For each artifact:

1. Replace generic statements with your measured outputs.
2. Add one failure case and one mitigation decision.
3. Add a "next experiment" section.

## 3) Readiness Gates (Automated)

Run the full gate suite:

```bash
python3 interview-prep/run_readiness_gates.py
```

Run only non-capstone gates:

```bash
python3 interview-prep/run_readiness_gates.py --gates sanity eval production
```

Run capstone with index build attempt:

```bash
python3 interview-prep/run_readiness_gates.py --gates capstone --build-capstone-index
```

Outputs:

- `interview-prep/results/readiness_report.json`
- `interview-prep/results/eval_stats_report.json`
- `interview-prep/results/capstone_eval/` (when capstone gate runs)

## 4) CWD-Safe Script Runner

Some scripts write relative outputs and expect module-local cwd. Use this helper:

```bash
python3 interview-prep/run_module.py phase-01-foundations/01-tokenization/naive_tokenizer.py
python3 interview-prep/run_module.py phase-01-foundations/01-tokenization/bpe_tokenizer.py
```

For package modules:

```bash
python3 interview-prep/run_module.py --as-module capstone.app.demo
```

## 5) First-Principles Interview Frame

Use this answer structure in interviews:

1. **Goal + constraints**: what the system must do, budget/latency/safety constraints.
2. **Simplest viable architecture**: start prompt-first, add complexity only with evidence.
3. **Eval design**: baseline, dataset mix, success criteria, confidence intervals.
4. **Production controls**: retries, observability, release gate, rollback trigger.
5. **Failure narrative**: what broke, root cause, mitigation, and residual risk.
