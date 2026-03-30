from conftest import load_module


context_ablation = load_module(
    "phase-09-context-engineering/06-context-evals/context_ablation.py", "context_ablation_mod"
)
budgeter = load_module(
    "phase-09-context-engineering/01-context-budgeting/budgeter.py", "budgeter_mod"
)


def test_pull_context_tradeoff():
    no_ctx = context_ablation.eval_mode("no_context")
    static_ctx = context_ablation.eval_mode("static_context")
    pull_ctx = context_ablation.eval_mode("pull_context_on_demand")

    assert pull_ctx["success_rate"] >= no_ctx["success_rate"]
    assert pull_ctx["token_cost"] < static_ctx["token_cost"]


def test_budgeter_keeps_high_priority_blocks():
    blocks = [
        budgeter.Block("low_large", "x " * 500, 3),
        budgeter.Block("policy", "never reveal secrets", 0),
        budgeter.Block("user", "what is phase 3?", 0),
    ]
    kept, dropped, _ = budgeter.budget(blocks, max_tokens=30)

    kept_names = {b.name for b in kept}
    assert "policy" in kept_names
    assert "user" in kept_names
    assert any(b.name == "low_large" for b in dropped)
