# L01: First Principles Mental Model

## Objective

Build a first-principles explanation of agent behavior from tokenization to the agent loop, with an early bridge to model adaptation cost.

## Timebox (90 minutes)

1. 10 min: first-principles framing
2. 55 min: hands-on runbook
3. 15 min: write evidence artifact
4. 10 min: checkoff and reflection

## Prerequisites

- Python environment activated
- Repo dependencies installed

## Runbook

```bash
python3 labs/scripts/run_lab.py --lab L01
```

Manual command sequence:

```bash
python3 interview-prep/run_module.py phase-01-foundations/01-tokenization/naive_tokenizer.py
python3 interview-prep/run_module.py phase-01-foundations/01-tokenization/bpe_tokenizer.py
python3 interview-prep/run_module.py phase-01-foundations/03-transformer-block/minimal_transformer.py
python3 interview-prep/run_module.py phase-11-fine-tuning/03-lora-explained/full_finetune_cost.py
```

The last command is an optional primer for why full fine-tuning is expensive before LoRA/QLoRA.

## Required Artifacts

- `labs/results/L01/first_principles_onepager.md`
- `labs/results/L01/checkoff.json`

## Pass Gate

- Correctly explains `Observe -> Decide -> Act -> Reflect -> Evaluate`.
- Includes one concrete failure mode and mitigation.
- References `Prompt -> RAG -> LoRA -> QLoRA` in the complexity ladder.
- Includes one sentence on why full fine-tuning is usually not the first choice.
