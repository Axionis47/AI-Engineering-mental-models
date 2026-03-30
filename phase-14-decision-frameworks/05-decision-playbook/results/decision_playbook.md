# Decision Playbook Results

## The 8-Step Process

1. **Define** the problem in one sentence
2. **List** constraints: latency, cost, reliability, scale
3. **Select** approach: prompting → RAG → fine-tuning
4. **Select** architecture: direct → chain → agent
5. **Assess** risks: identify top 3 and their mitigations
6. **Generate** checklist: what must happen before deployment
7. **Build** the simplest version that could work
8. **Eval** before adding any complexity

## Scenario Results

| Scenario | Approach | Architecture | Complexity | Setup Time |
|----------|----------|-------------|------------|------------|
| Knowledge Base Q&A | RAG | Direct Call | Low | 1-2 days |
| Bug Triage | RAG + Fine-Tune | Tool Chain | Medium | 1-2 weeks |
| Research Assistant | Prompting | Single Agent | High | 3-4 weeks |

## Risk Profile by Architecture

| Architecture | Total Risk Score | After Mitigation | Reduction |
|-------------|-----------------|------------------|-----------|
| Direct Call | 5.6 | 2.1 | 63% |
| RAG | 9.2 | 3.5 | 62% |
| Agent | 14.8 | 5.2 | 65% |
| Fine-Tuning | 10.0 | 3.8 | 62% |

## Checklist Sizes

| Scenario | Architecture | Items | Safety-Critical |
|----------|-------------|-------|----------------|
| Simple FAQ | Direct | 15 | No |
| Legal Q&A | RAG | 28 | Yes |
| Customer Agent | Agent | 25 | No |
| Medical Reports | Fine-Tune | 32 | Yes |

## The Rule

This process takes 30 minutes. Building the wrong architecture takes 3 months. Always run the playbook before writing code.
