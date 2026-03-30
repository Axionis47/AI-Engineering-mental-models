# OrbitOps API

## Base URL
`http://localhost:9000`

## Endpoints
- `POST /run` — run a task
- `GET /status/{run_id}` — check status
- `POST /cancel/{run_id}` — cancel a run

## Rate Limits
- 120 requests per minute per token

## Idempotency
- `Idempotency-Key` header is required for `POST /run`.
