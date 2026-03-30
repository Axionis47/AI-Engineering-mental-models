# Applied AI Engineering Labs (11 x 90 Minutes)

This lab track turns the repository into a hands-on curriculum with explicit outputs and pass/fail checkoffs.

## Program At A Glance

- Format: 11 core labs
- Duration: 90 minutes per lab
- Target: interview-ready Applied AI Engineer
- Canonical workflow: multi-agent orchestration from prototype to production

## Lab Index

| Lab | Title | Core Focus | Key Output |
|---|---|---|---|
| L01 | First Principles | LLM loop and foundational intuition | `first_principles_onepager.md` |
| L02 | Memory + RAG | Retrieval quality and token-cost tradeoffs | `retrieval_tradeoff.md` |
| L03 | Tooling + Reliability | Failure modes and mitigation strategies | `tool_failure_matrix.md` |
| L04 | Planning + Frameworks | Raw loop vs LangChain/LangGraph mapping | `raw_loop_vs_framework.md` |
| L05 | Multi-Agent Orchestration | Manager-worker decomposition and justification | `orchestration_decision.md` |
| L06 | Async + Streaming + Events | Sequential vs concurrent latency behavior | `async_latency_benchmark.md` |
| L07 | Agentic Evals | Baseline vs candidate and confidence reporting | `eval_report.json`, `eval_interpretation.md` |
| L08 | Production Infra + LLMOps | Release controls and canary policy | `release_gate_memo.md` |
| L09 | Workflow Conversion | Prototype to gated end-to-end workflow | `workflow_conversion_spec.md` |
| L10 | Interview Defense + Capstone | Final architecture defense packet | `interview_packet.md` |
| L11 | LoRA + QLoRA Fundamentals | First-principles model adaptation and quantization tradeoffs | `lora_qlora_fundamentals.md`, `lora_qlora_metrics.json` |

## Run Labs

Run one lab:

```bash
python3 labs/scripts/run_lab.py --lab L01
```

Validate one lab:

```bash
python3 labs/scripts/check_lab.py --lab L01
```

Validate all labs:

```bash
python3 labs/scripts/check_lab.py --all
```

Schema validation only (manifests + existing checkoffs):

```bash
python3 labs/scripts/check_lab.py --all --schema-only
```

Run full program gate:

```bash
python3 labs/scripts/run_program_gate.py
```

Default critical labs are `L01`, `L05`, `L07`, `L08`, `L10`, and `L11`.

## Results Convention

- `labs/results/L01/...` through `labs/results/L11/...`
- Every lab requires:
  - one evidence artifact
  - one checkoff artifact (`checkoff.json`)

## 90-Minute Session Structure

1. 10 min: objective and first-principles framing
2. 55 min: hands-on execution
3. 15 min: evidence write-up
4. 10 min: checkoff and reflection

## Schemas

- Manifest schema: `labs/lab_manifest.schema.json`
- Checkoff schema: `labs/checkoff.schema.json`

Use these schemas as the single source of truth for lab automation.
