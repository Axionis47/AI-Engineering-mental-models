# Agentic AI Fundamentals

> A first-principles journey from "What is a token?" to "How do I deploy a production multi-agent system?"

## Philosophy

This repository tells a **story**. Each phase builds on the last, creating deep intuition through minimal but impactful implementations. We don't just show you *how* — we show you *why* other approaches fail.

All model calls now run **locally via Ollama by default**, so you can complete the full repo without API keys.

See `FIRST_PRINCIPLES.md` for the core mental model behind every phase.

```mermaid
graph LR
    A[Phase 1: Foundations] --> B[Phase 2: Memory]
    B --> C[Phase 3: Tools]
    C --> D[Phase 4: Planning]
    D --> E[Phase 5: Multi-Agent]
    E --> F[Phase 6: Multimodal]
    F --> G[Phase 7: Evals]
    G --> H[Phase 8: Production]
    H --> I[Phase 9: Context]
    I --> J[Capstone]

    I --> K[Phase 10: Adv. RAG]
    I --> L[Phase 11: Fine-Tuning]
    I --> M[Phase 12: Streaming]
    I --> N[Phase 13: Safety]
    I --> O[Phase 14: Decisions]

    style A fill:#e1f5fe
    style J fill:#c8e6c9
    style K fill:#fff9c4
    style L fill:#fff9c4
    style M fill:#fff9c4
    style N fill:#fff9c4
    style O fill:#fff9c4
```

## The Journey

| Phase | Title | Key Question | Key Insight |
|-------|-------|--------------|-------------|
| 1 | **Foundations** | What makes AI "think"? | An LLM is a next-token predictor. Everything else is emergent. |
| 2 | **Memory & Context** | How do agents remember? | Memory is what separates a chatbot from an agent. |
| 3 | **Tool Use** | How do agents act? | Tools don't make agents smarter. They make agents *grounded*. |
| 4 | **Planning & Reasoning** | How do agents plan? | Planning is thinking before acting. Reflection is learning after. |
| 5 | **Multi-Agent** | How do agents collaborate? | The best agent system is the simplest one that solves your problem. |
| 6 | **Multimodal** | How do agents see? | Multimodal isn't about adding vision. It's about unified understanding. |
| 7 | **Agentic Evals** | How do we measure agents? | You can't improve what you can't measure. |
| 8 | **Production** | How do we deploy agents? | A production agent is 20% AI and 80% engineering. |
| 9 | **Context Engineering** | How do we shape model behavior? | Context is the model's world. Engineer it. |
| 10 | **Advanced RAG** | How do we build RAG that works? | Retrieval quality is the bottleneck, not generation. |
| 11 | **Fine-Tuning** | When do we change the model itself? | Fine-tuning changes what the model IS. RAG changes what it SEES. |
| 12 | **Streaming & Async** | How do we make agents responsive? | Latency is a feature. Streaming makes agents feel alive. |
| 13 | **Safety & Alignment** | How do we keep agents safe? | Safety is a constraint, not a feature. |
| 14 | **Decision Frameworks** | What should we actually build? | The best system is the simplest one that solves the problem. |

## Repository Structure

```
agentic-ai-fundamentals/
├── phase-01-foundations/        # Tokenization → Attention → Transformers → Prompting
├── phase-02-memory-context/     # Embeddings → Vector Stores → RAG → Memory Types
├── phase-03-tool-use/           # Function Calling → Tool Design → Error Handling
├── phase-04-planning-reasoning/ # CoT → ToT → Self-Reflection → Evaluation
├── phase-05-multi-agent/        # Communication → Orchestration → Specialized Teams
├── phase-06-multimodal/         # Vision → Documents → Video Understanding
├── phase-07-agentic-evals/      # Thought Process → Tool Selection → Task Completion
├── phase-08-production/         # Reliability → Observability → Cost → Security
├── phase-09-context-engineering/ # Budgeting → Retrieval → Compression → Assembly
├── phase-10-advanced-rag/       # Chunking → Query Engineering → Re-ranking → Recursive Retrieval
├── phase-11-fine-tuning/        # LoRA → Dataset Engineering → SFT → Alignment
├── phase-12-streaming-async/    # Streaming → Async Tools → Events → Real-Time Agents
├── phase-13-safety-alignment/   # Attacks → Guards → Red-Teaming → HITL → Safety Evals
├── phase-14-decision-frameworks/# Approach Selection → Architecture → Cost → Failures → Playbook
├── llm/                         # Ollama client wrapper
├── llmops/                      # Prompt registry, SLOs, incident playbooks
├── FIRST_PRINCIPLES.md          # Core mental model (read this first)
├── patterns/                    # Reusable recursive loops (pattern library)
├── system-design-workbook/      # Compose patterns into real architectures
├── production-track/            # Real tools, failure injection, CI gating
├── interview-prep/              # 4-6 week interview-readiness track + gate scripts
├── labs/                        # 11 lab curriculum + manifests + pass/fail gates (includes LoRA/QLoRA)
└── capstone/                    # Full Production Agentic System
```

## Quick Start

### Prerequisites

- Python 3.10+
- Ollama (recommended for local LLMs)

### Setup

```bash
# Clone the repository
git clone <repo-url>
cd agentic-ai-fundamentals

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Optional: set up .env (NEVER commit this!)
cp .env.example .env
```

If using Ollama:

```bash
ollama pull llama3.2
ollama serve
```

### Running Examples

Each phase is self-contained. Start with Phase 1, or use `START_HERE.md` for a beginner/intermediate path:

```bash
cd phase-01-foundations/01-tokenization
python naive_tokenizer.py
python bpe_tokenizer.py
```

### Local LLM Option (No API Keys)

If you have Ollama running locally, you can run evals with:

```bash
OLLAMA_MODEL=llama3.2 OLLAMA_HOST=http://localhost:11434 \
python phase-07-agentic-evals/04-harness/runner.py --agent ollama --evals phase-07-agentic-evals/04-harness/evals.json
```

## Learning Path

### Recommended Approach

1. **Read the README** in each phase first — it tells the story
2. **Run the "naive" version** — see why simple approaches fail
3. **Run the improved version** — understand the fix
4. **Study the comparison** — internalize the insight
5. **Move to the next module** — build on your understanding

### Interview-Readiness Track

For a decision-complete Applied AI Engineer prep flow, use:

- `interview-prep/README.md` (week-by-week track)
- `interview-prep/run_readiness_gates.py` (sanity/eval/production/capstone gates)
- `interview-prep/run_module.py` (cwd-safe script runner)

### Lab-First Track

If you prefer hands-on labs with explicit artifacts and pass/fail checks:

- `labs/README.md` (11 x 90-minute labs, includes LoRA/QLoRA fundamentals)
- `labs/scripts/run_lab.py` (execute one lab)
- `labs/scripts/check_lab.py` (validate outputs/checkoff)
- `labs/scripts/run_program_gate.py` (program-level gate)

### Each Phase Contains

- `README.md` — Story, concepts, Mermaid diagrams
- Numbered folders — Progressive implementations
- `results/` — Markdown analysis with visualizations
- `.env.example` — Configuration template

## Tech Stack

| Component | Choice | Why |
|-----------|--------|-----|
| LLM (Local) | Ollama | Run all demos without API keys |
| LLM (Hosted) | Anthropic Claude (optional) | Reference quality and comparison |
| Framework | LangChain / CrewAI | Industry standard, with explanations of internals |
| Vector Store | FAISS / Chroma | Simple to set up, scales well |
| Visualization | Mermaid | Inline diagrams in Markdown |

## Contributing

This is a learning repository. Contributions that improve clarity, fix bugs, or add helpful examples are welcome.

## License

MIT

---

> "The best way to understand something is to build it from scratch, fail, and then understand why the 'right' way works."
