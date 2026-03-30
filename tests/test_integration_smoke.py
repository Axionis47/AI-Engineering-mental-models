from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]


def run(cmd: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)


def test_runner_smoke_with_20_jsonl_cases(tmp_path: Path):
    src = REPO / "phase-07-agentic-evals/05-datasets/datasets/interview_300_v1.jsonl"
    dst = tmp_path / "subset20.jsonl"
    dst.write_text("\n".join(src.read_text(encoding="utf-8").splitlines()[:20]) + "\n", encoding="utf-8")

    out = tmp_path / "results.jsonl"
    summary = tmp_path / "summary.json"

    proc = run(
        [
            sys.executable,
            "phase-07-agentic-evals/04-harness/runner.py",
            "--agent",
            "mock",
            "--evals",
            str(dst),
            "--out",
            str(out),
            "--summary",
            str(summary),
            "--run-id",
            "test_smoke",
            "--dataset-version",
            "interview_300_v1",
            "--seed",
            "42",
        ]
    )

    assert proc.returncode == 0, proc.stderr
    assert out.exists()
    assert summary.exists()
    assert len(out.read_text(encoding="utf-8").splitlines()) == 20


def test_capstone_eval_runner_outputs_files(tmp_path: Path):
    src = REPO / "capstone/evals/cases.jsonl"
    dst = tmp_path / "capstone_subset.jsonl"
    dst.write_text("\n".join(src.read_text(encoding="utf-8").splitlines()[:2]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "capstone_results"

    proc = run(
        [
            sys.executable,
            "capstone/evals/run_evals.py",
            "--cases",
            str(dst),
            "--out-dir",
            str(out_dir),
            "--run-id",
            "capstone_smoke",
            "--seed",
            "42",
        ]
    )

    assert proc.returncode == 0, proc.stderr
    results = out_dir / "results.jsonl"
    summary = out_dir / "summary.json"
    assert results.exists()
    assert summary.exists()
    data = json.loads(summary.read_text(encoding="utf-8"))
    assert data["total_cases"] == 2


def test_canary_gate_blocks_regression():
    proc = run(
        [
            sys.executable,
            "phase-08-production/06-llmops/canary_gate.py",
            "--summary",
            "phase-08-production/06-llmops/sample_summary.json",
            "--slo-file",
            "llmops/slo.yaml",
            "--max-safety-violations",
            "0",
        ]
    )

    assert proc.returncode != 0
    assert "FAIL" in proc.stdout
