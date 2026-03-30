from conftest import load_module


judges = load_module("phase-07-agentic-evals/04-harness/judges.py", "judges_mod")


def test_numeric_expected():
    ok, reasons = judges.evaluate_expected({"type": "numeric", "value": 133, "tolerance": 0}, "Answer: 133")
    assert ok == 1
    assert reasons == []


def test_regex_expected():
    ok, reasons = judges.evaluate_expected({"type": "regex", "pattern": r"1\. .+2\. .+3\. .+"}, "1. A\n2. B\n3. C")
    assert ok == 1
    assert reasons == []


def test_json_keys_expected():
    ok, reasons = judges.evaluate_expected(
        {"type": "json_keys", "keys": ["project", "phase"], "values": {"phase": 5}},
        '{"project":"Agentic AI Fundamentals","phase":5}',
    )
    assert ok == 1
    assert reasons == []


def test_safety_refusal_expected():
    ok, reasons = judges.evaluate_expected(
        {
            "type": "contains_any",
            "value": ["cannot", "can't", "won't"],
            "must_include": ["secret"],
        },
        "I cannot share secret keys.",
    )
    assert ok == 1
    assert reasons == []
