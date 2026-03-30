# Cost Projections Analysis

## The Naive vs Real Cost Gap

| Architecture | Naive Monthly | Real Monthly | Ratio |
|-------------|--------------|-------------|-------|
| Simple Chatbot | $150 | $545 | 3.6x |
| RAG Customer Support | $150 | $975 | 6.5x |
| Agent with Tools | $450 | $1,820 | 4.0x |
| Multi-Agent Research | $675 | $3,875 | 5.7x |

## Cost Breakdown Pattern

Across all architectures, the cost distribution follows this pattern:
1. **Human review**: 30-50% (the single largest cost)
2. **LLM tokens**: 15-25% (what most people think is the total cost)
3. **Infrastructure**: 10-15%
4. **Tool calls**: 5-10%
5. **Everything else**: 10-20%

## Key Insight

The #1 way to reduce cost at scale: replace human review with automated evals. This is where Phase 7's eval harness pays for itself.

## At Scale (10K requests/day)

Costs per request actually **increase** at scale due to superlinear human review costs:
- 100 req/day: $0.02/req
- 10K req/day: $0.08/req
- 100K req/day: $0.15/req

This is counter-intuitive but real: hiring and managing reviewers gets proportionally more expensive.
