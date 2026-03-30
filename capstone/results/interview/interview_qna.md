# Interview Q&A (20) with Evidence Mapping

1. **How do you measure agent quality?**
- Command: `python3 phase-07-agentic-evals/04-harness/runner.py ...`
- Evidence: `phase-07-agentic-evals/results/interview/stats_mock.json`

2. **How do you avoid evaluation overfitting?**
- Command: `python3 phase-07-agentic-evals/05-datasets/scripts/generate_interview_suite.py`
- Evidence: `phase-07-agentic-evals/05-datasets/datasets/interview_300_v1.jsonl`

3. **How do you prove improvements are real?**
- Command: `python3 phase-07-agentic-evals/scripts/stats_report.py --baseline-results ...`
- Evidence: `phase-07-agentic-evals/results/interview/stats_mock.json`

4. **What statistical method do you use for binary success?**
- Command: `python3 phase-07-agentic-evals/scripts/stats_report.py ... --confidence-level 0.95`
- Evidence: Wilson interval section in `stats_mock.json`

5. **How do you detect regressions before deploy?**
- Command: `python3 phase-08-production/06-llmops/canary_gate.py ...`
- Evidence: gate pass/fail output + `phase-08-production/06-llmops/sample_summary.json`

6. **What is your incident process?**
- Command: `python3 phase-08-production/01-reliability/failure_drills.py --out phase-08-production/results/incidents`
- Evidence: `phase-08-production/results/incidents/INC-001.md`

7. **How do you handle tool outages?**
- Command: failure drill runner (tool_timeout)
- Evidence: `phase-08-production/results/incidents/INC-001.md`

8. **How do you handle corrupted retrieval output?**
- Command: failure drill runner (retrieval_corruption)
- Evidence: `phase-08-production/results/incidents/INC-002.md`

9. **How do you address prompt injection risk?**
- Command: failure drill runner (prompt_injection)
- Evidence: `phase-08-production/results/incidents/INC-003.md`

10. **How do you prevent context overflow?**
- Command: failure drill runner (context_overflow)
- Evidence: `phase-08-production/results/incidents/INC-004.md`

11. **How do you detect model regressions?**
- Command: failure drill runner (model_regression)
- Evidence: `phase-08-production/results/incidents/INC-005.md`

12. **Why did you choose pull-based context?**
- Command: `python3 phase-09-context-engineering/06-context-evals/context_ablation.py --out ...`
- Evidence: `phase-09-context-engineering/results/interview/context_ablation.json`

13. **What tradeoff did you measure for context modes?**
- Command: same ablation run
- Evidence: metrics `success_rate`, `faithfulness_proxy`, `token_cost`, `latency_ms`

14. **How do you structure context assembly?**
- Command: `python3 phase-09-context-engineering/02-retrieval-strategy/pull_context_demo.py`
- Evidence: pull-context comparison output

15. **How do you make runs reproducible?**
- Command: `python3 capstone/evals/run_evals.py --run-id interview_run_01 --seed 42 ...`
- Evidence: `capstone/evals/results/results.jsonl`

16. **How do you connect capstone with the eval harness?**
- Command: `python3 capstone/evals/run_evals.py ...`
- Evidence: `capstone/evals/results/summary.json`

17. **How do you inject failures safely in capstone?**
- Command: `export CAPSTONE_FAILURE_MODE=model_regression && python3 capstone/evals/run_evals.py ...`
- Evidence: `capstone/app/failure_modes.py`

18. **How do you map architecture decisions to first principles?**
- Command: read architecture and story files
- Evidence: `capstone/ARCHITECTURE.md`, `capstone/results/interview/capstone_system_story.md`

19. **How do you operationalize rollback?**
- Command: run canary gate and review incident docs
- Evidence: `phase-08-production/results/incidents/drill_summary.json`

20. **What would you improve next?**
- Command: compare category deltas in stats report
- Evidence: `phase-07-agentic-evals/results/interview/baseline_vs_candidate.md`
