# Start Here (Beginner → Intermediate)

This repo is designed as a progressive learning track. Use the paths below depending on your level and time.

---

## Beginner Path (Core Building Blocks)

Focus on fundamentals and the minimum agent loop.

1. **Phase 1: Foundations** – tokens, attention, transformers
2. **Phase 2: Memory & Context** – embeddings, retrieval, memory types
3. **Phase 3: Tool Use** – function calling, tool design, error handling
4. **Phase 4: Planning & Reasoning** – decomposition and reflection
5. **FIRST_PRINCIPLES.md** – the system mental model

Recommended pacing: 1–2 modules per session.

---

## Intermediate Path (System Design + Reliability)

Add evaluation, production engineering, and context control.

5. **Phase 5: Multi‑Agent** – collaboration and orchestration
6. **Phase 6: Multimodal** – vision and document understanding
7. **Phase 7: Agentic Evals** – harness, datasets, scoring, visuals
8. **Phase 8: Production** – reliability, observability, cost, security
9. **Phase 9: Context Engineering** – budgeting, retrieval, compression
10. **LLMOps** – see `phase-08-production/06-llmops/`
11. **Capstone** – end-to-end system in `capstone/`

---

## Interview-Readiness Path (4-6 Weeks)

If your goal is Applied AI Engineer interview prep, use:

- `interview-prep/README.md` for week-by-week execution
- `interview-prep/run_readiness_gates.py` for readiness gates
- `interview-prep/run_module.py` for cwd-safe script execution

Quick run:

```bash
python3 interview-prep/run_readiness_gates.py --gates sanity eval production
```

---

## Lab-First Path (11 x 90 Minutes)

If you want a hands-on lab curriculum with explicit artifacts and pass/fail gates:

- `labs/README.md` for the full lab index
- `python3 labs/scripts/run_lab.py --lab L01` to run a lab
- `python3 labs/scripts/run_lab.py --lab L11` for dedicated LoRA/QLoRA fundamentals
- `python3 labs/scripts/check_lab.py --lab L01` to validate artifacts
- `python3 labs/scripts/run_program_gate.py` for program-level status

---

## Run Without API Keys (Local‑Only)

You can run most demos without any API key. For local LLM evals:

- Install and run Ollama
- `ollama pull llama3.2`
- `ollama serve`
- Set `OLLAMA_MODEL` and `OLLAMA_HOST` (defaults work for local)
- Run the Phase 7 eval harness with `--agent ollama`

---

## Run With API Keys (Optional)

If you want to compare hosted models later, add API keys in `.env`.

---

## Rule of Thumb

Always run the **naive** version first, then the improved version. The contrast teaches the pattern.

Note: Some older docstrings mention Claude; the demos now run on local Ollama by default.

---

## Advanced Path (Specialization & Deep Dives)

Go deeper into production-critical topics after completing the intermediate path.

12. **Phase 10: Advanced RAG** – chunk optimization, query engineering, re-ranking, hybrid search
13. **Phase 11: Fine-Tuning** – LoRA, dataset engineering, alignment (needs ~8GB RAM for Module 04)
14. **Phase 12: Streaming & Async** – real-time agents, concurrent tool calls, event-driven patterns
15. **Phase 13: Safety & Alignment** – red-teaming, human-in-the-loop, adversarial testing
16. **Phase 14: Decision Frameworks** – when to use what, cost modeling, failure post-mortems

Recommended order: Start with Phase 14 (Decision Frameworks) to build the "when to use what" mental model, then explore the others based on your needs.
