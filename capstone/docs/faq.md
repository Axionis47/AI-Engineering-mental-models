# OrbitOps FAQ

**Q: What is the main KPI?**
A: Cost per success.

**Q: How do I reset a failed run?**
A: Use `POST /cancel/{run_id}` then re‑run with a new Idempotency-Key.

**Q: What is the recommended canary duration?**
A: 30 minutes at 5% traffic.
