# OrbitOps Operations

## SLOs
- Success rate >= 0.85
- P95 latency <= 1200 ms
- Cost per success <= $0.01

## Deployment
- Canary: 5% traffic for 30 minutes
- Rollback if SLOs fail

## Monitoring
- Track tool errors
- Track model routing decisions
