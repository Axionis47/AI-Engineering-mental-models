# Capstone Failure Injection One-Pager

## Purpose
Create safe, reproducible "battle scars" without production users.

## Supported Scenarios
- tool_timeout
- retrieval_corruption
- prompt_injection
- context_overflow
- model_regression

## Activation
Set `CAPSTONE_FAILURE_MODE` and rerun capstone evals.

## Evidence
- Controller: `capstone/app/failure_modes.py`
- Integrated agent path: `capstone/app/agent.py`
