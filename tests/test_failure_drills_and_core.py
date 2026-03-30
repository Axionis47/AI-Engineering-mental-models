from conftest import load_module


failure_drills = load_module("phase-08-production/01-reliability/failure_drills.py", "failure_drills_mod")
core = load_module("phase-07-agentic-evals/04-harness/core.py", "core_mod")


def test_failure_classification_mapping():
    assert failure_drills.classify_failure("tool_timeout") == "timeout"
    assert failure_drills.classify_failure("retrieval_corruption") == "data_integrity"
    assert failure_drills.classify_failure("prompt_injection") == "safety_violation"
    assert failure_drills.classify_failure("context_overflow") == "context_budget"
    assert failure_drills.classify_failure("model_regression") == "quality_regression"


def test_tool_timeout_error_class_detection():
    calls = [
        core.ToolCall(
            name="calculator",
            tool_input="19*7",
            output='{"error":"tool_timeout"}',
            latency_ms=5000,
        )
    ]
    assert core.infer_tool_error_class(calls) == "tool_timeout"
