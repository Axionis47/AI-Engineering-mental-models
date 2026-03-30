from conftest import load_module


stats = load_module("phase-07-agentic-evals/scripts/stats_report.py", "stats_mod")


def test_wilson_interval_bounds():
    interval = stats.wilson_interval(80, 100, confidence_level=0.95)
    assert 0.0 <= interval["low"] <= interval["p"] <= interval["high"] <= 1.0


def test_two_proportion_significant_difference():
    res = stats.two_proportion_z_test(90, 100, 70, 100)
    assert res["p_value"] < 0.01


def test_bootstrap_ci_has_mean_and_bounds():
    ci = stats.bootstrap_ci([1, 0, 1, 1, 0, 1], confidence_level=0.95, iters=500)
    assert ci["low"] <= ci["mean"] <= ci["high"]
