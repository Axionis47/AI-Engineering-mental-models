# Lab Checkoff Template

Use this JSON payload for `checkoff.json`:

```json
{
  "lab_id": "L01",
  "status": "in_progress",
  "artifacts": [
    {
      "path": "labs/results/L01/first_principles_onepager.md",
      "exists": false,
      "notes": "Evidence summary"
    },
    {
      "path": "labs/results/L01/checkoff.json",
      "exists": true,
      "notes": "Primary checkoff artifact"
    }
  ],
  "metrics": {
    "quality_score": 0.0
  },
  "review_notes": "",
  "timestamp": "2026-02-24T00:00:00Z"
}
```

Status values:

- `not_started`
- `in_progress`
- `pass`
- `fail`
- `blocked`
