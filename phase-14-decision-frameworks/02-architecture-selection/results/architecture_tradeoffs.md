# Architecture Tradeoffs Analysis

## Architecture Scoring Results

Across 5 constraint scenarios, the advisor recommended:

| Recommendation | Times Chosen | Typical Constraint Profile |
|---------------|-------------|---------------------------|
| Direct LLM Call | 1/5 | Low latency, high reliability, simple task |
| RAG Pipeline | 2/5 | Custom knowledge, moderate latency tolerance |
| Single Agent | 2/5 | Multi-step, high latency tolerance, needs tools |
| Multi-Agent | 0/5 | Disqualified by cost or latency in every scenario |

## The Complexity Tax

Each step up the architecture ladder costs roughly:
- **2-3x** more latency
- **2-5x** more cost
- **1.5-2x** more failure modes
- **2-3x** more debugging time

## When Multi-Agent Actually Makes Sense

Multi-agent was disqualified in all 5 test scenarios. It wins only when:
1. Subtasks are truly independent and parallelizable
2. Each subtask needs fundamentally different tools/models
3. Latency tolerance is > 60 seconds
4. Cost tolerance is > $1.00 per request
