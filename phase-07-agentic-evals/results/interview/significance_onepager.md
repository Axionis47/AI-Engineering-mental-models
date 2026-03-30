# Significance One-Pager

## Purpose
Separate true improvements from random variance.

## Methods
- Bootstrap CI for mean success.
- Wilson interval for binary success proportion.
- Two-proportion z-test for candidate vs baseline.
- Cohen's h for effect size.

## Decision Use
- Ship only if delta is meaningful and statistically credible.
- Investigate category-level effects when aggregate improvement is small.

## Evidence
- Script: `phase-07-agentic-evals/scripts/stats_report.py`
- Output: `phase-07-agentic-evals/results/interview/stats_mock.json`
