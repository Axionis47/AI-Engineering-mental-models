# 08 - Production

> *"The goal isn't to run evals once. It's to make evals part of shipping."*

## Production Checklist

- [ ] Evals run in CI/CD
- [ ] Golden set gated for releases
- [ ] Regression set always green
- [ ] Failures produce human-readable reports
- [ ] Cost and latency tracked over time

---

## Deployment Flow (CI Gate)

```mermaid
flowchart LR
    A[Code Change] --> B[Run Evals]
    B --> C{Pass Threshold?}
    C -- Yes --> D[Deploy]
    C -- No --> E[Block Release]
```

---

## Monitoring in Production

Track daily:
- Success rate drift
- Cost per success
- Safety failure rate

Add new regressions immediately.

---

## Guardrails

- Always run **regression** before release
- Sample **live traffic** nightly
- Compare against last stable version
