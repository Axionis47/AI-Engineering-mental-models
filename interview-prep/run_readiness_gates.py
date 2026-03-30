#!/usr/bin/env python3
"""
Run interview-readiness gates for this repository.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
from typing import List, Sequence
from urllib.error import URLError
from urllib.request import urlopen


REPO_ROOT = Path(__file__).resolve().parents[1]
PREP_ROOT = Path(__file__).resolve().parent
DEFAULT_REPORT_PATH = PREP_ROOT / "results" / "readiness_report.json"


@dataclass
class StepResult:
    name: str
    command: str
    cwd: str
    expected: str
    returncode: int
    passed: bool
    duration_s: float
    stdout_tail: str
    stderr_tail: str


@dataclass
class GateResult:
    name: str
    status: str
    reason: str
    steps: List[StepResult]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run interview-readiness gates.")
    parser.add_argument(
        "--gates",
        nargs="+",
        choices=["all", "sanity", "eval", "production", "capstone"],
        default=["all"],
        help="Which gates to run.",
    )
    parser.add_argument(
        "--build-capstone-index",
        action="store_true",
        help="Build capstone RAG index before capstone gate.",
    )
    parser.add_argument(
        "--strict-skips",
        action="store_true",
        help="Treat skipped gates as failures.",
    )
    parser.add_argument(
        "--ollama-host",
        default=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
        help="Ollama host used for capstone checks.",
    )
    parser.add_argument(
        "--timeout-seconds",
        type=int,
        default=240,
        help="Per-command timeout in seconds.",
    )
    parser.add_argument(
        "--out",
        default=str(DEFAULT_REPORT_PATH),
        help="Path for JSON report.",
    )
    return parser.parse_args()


def tail(text: str, lines: int = 25) -> str:
    if not text:
        return ""
    parts = text.strip().splitlines()
    return "\n".join(parts[-lines:])


def run_command(
    name: str,
    cmd: Sequence[str],
    *,
    cwd: Path = REPO_ROOT,
    expected: str = "success",
    timeout_seconds: int = 240,
) -> StepResult:
    start = time.perf_counter()
    stdout = ""
    stderr = ""
    returncode = 124

    try:
        completed = subprocess.run(
            list(cmd),
            cwd=str(cwd),
            text=True,
            capture_output=True,
            timeout=timeout_seconds,
            env=os.environ.copy(),
        )
        returncode = int(completed.returncode)
        stdout = completed.stdout
        stderr = completed.stderr
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout or "").strip()
        timeout_msg = f"[timeout] command exceeded {timeout_seconds}s"
        stderr = ((exc.stderr or "").strip() + "\n" + timeout_msg).strip()

    duration = round(time.perf_counter() - start, 3)
    passed = (expected == "success" and returncode == 0) or (expected == "failure" and returncode != 0)

    return StepResult(
        name=name,
        command=shlex.join(list(cmd)),
        cwd=str(cwd),
        expected=expected,
        returncode=returncode,
        passed=passed,
        duration_s=duration,
        stdout_tail=tail(stdout),
        stderr_tail=tail(stderr),
    )


def compute_gate_status(steps: List[StepResult], skipped_reason: str = "") -> GateResult:
    if skipped_reason:
        return GateResult(name="", status="SKIPPED", reason=skipped_reason, steps=steps)
    failed = [step for step in steps if not step.passed]
    if failed:
        return GateResult(name="", status="FAIL", reason=f"{len(failed)} step(s) failed", steps=steps)
    return GateResult(name="", status="PASS", reason="", steps=steps)


def is_ollama_reachable(ollama_host: str) -> bool:
    host = ollama_host.rstrip("/")
    try:
        with urlopen(f"{host}/api/tags", timeout=2) as response:
            return response.status == 200
    except (URLError, ValueError):
        return False


def run_sanity_gate(timeout_seconds: int) -> GateResult:
    steps = [
        run_command(
            "pytest",
            ["python3", "-m", "pytest", "-q"],
            timeout_seconds=timeout_seconds,
        )
    ]
    gate = compute_gate_status(steps)
    gate.name = "sanity"
    return gate


def run_eval_gate(timeout_seconds: int) -> GateResult:
    stats_out = PREP_ROOT / "results" / "eval_stats_report.json"
    steps = [
        run_command(
            "generate_sample_results",
            ["python3", "phase-07-agentic-evals/scripts/generate_sample_results.py"],
            timeout_seconds=timeout_seconds,
        ),
        run_command(
            "stats_report",
            [
                "python3",
                "phase-07-agentic-evals/scripts/stats_report.py",
                "--results",
                "phase-07-agentic-evals/results/sample_runs/results.jsonl",
                "--out",
                str(stats_out),
            ],
            timeout_seconds=timeout_seconds,
        ),
    ]
    gate = compute_gate_status(steps)
    gate.name = "eval"
    return gate


def run_production_gate(timeout_seconds: int) -> GateResult:
    steps = [
        run_command(
            "retry_demo",
            ["python3", "phase-08-production/01-reliability/retry_demo.py"],
            timeout_seconds=timeout_seconds,
        ),
        run_command(
            "monitoring_demo",
            ["python3", "phase-08-production/06-llmops/monitoring_demo.py"],
            timeout_seconds=timeout_seconds,
        ),
        run_command(
            "canary_gate_block",
            [
                "python3",
                "phase-08-production/06-llmops/canary_gate.py",
                "--summary",
                "phase-08-production/06-llmops/sample_summary.json",
                "--slo-file",
                "llmops/slo.yaml",
            ],
            expected="failure",
            timeout_seconds=timeout_seconds,
        ),
        run_command(
            "canary_gate_ship",
            [
                "python3",
                "phase-08-production/06-llmops/canary_gate.py",
                "--summary",
                "phase-08-production/06-llmops/sample_summary.json",
                "--min-success",
                "0.75",
                "--max-p95",
                "2000",
                "--max-cost",
                "0.01",
                "--max-safety-violations",
                "0",
            ],
            timeout_seconds=timeout_seconds,
        ),
    ]
    gate = compute_gate_status(steps)
    gate.name = "production"
    return gate


def run_capstone_gate(
    timeout_seconds: int,
    *,
    ollama_host: str,
    build_capstone_index: bool,
) -> GateResult:
    steps: List[StepResult] = []
    base = REPO_ROOT / "capstone"
    index_path = base / "rag" / "index.npz"
    metadata_path = base / "rag" / "metadata.json"

    if build_capstone_index:
        steps.append(
            run_command(
                "build_rag_index",
                ["python3", "capstone/rag/ingest.py"],
                timeout_seconds=timeout_seconds,
            )
        )
        if not steps[-1].passed:
            gate = compute_gate_status(steps)
            gate.name = "capstone"
            return gate

    if not index_path.exists() or not metadata_path.exists():
        gate = compute_gate_status(
            steps,
            skipped_reason=(
                "Capstone index missing. Run with --build-capstone-index or run "
                "`python3 capstone/rag/ingest.py` once with network access."
            ),
        )
        gate.name = "capstone"
        return gate

    if not is_ollama_reachable(ollama_host):
        gate = compute_gate_status(
            steps,
            skipped_reason=f"Ollama not reachable at {ollama_host}. Start Ollama and rerun capstone gate.",
        )
        gate.name = "capstone"
        return gate

    cap_out = PREP_ROOT / "results" / "capstone_eval"
    steps.extend(
        [
            run_command(
                "capstone_demo",
                ["python3", "-m", "capstone.app.demo"],
                timeout_seconds=timeout_seconds,
            ),
            run_command(
                "capstone_eval",
                [
                    "python3",
                    "capstone/evals/run_evals.py",
                    "--out-dir",
                    str(cap_out),
                    "--run-id",
                    "interview_readiness",
                ],
                timeout_seconds=timeout_seconds,
            ),
            run_command(
                "capstone_stats_report",
                [
                    "python3",
                    "phase-07-agentic-evals/scripts/stats_report.py",
                    "--results",
                    str(cap_out / "results.jsonl"),
                    "--out",
                    str(cap_out / "stats_report.json"),
                ],
                timeout_seconds=timeout_seconds,
            ),
        ]
    )
    gate = compute_gate_status(steps)
    gate.name = "capstone"
    return gate


def selected_gates(raw: Sequence[str]) -> List[str]:
    if "all" in raw:
        return ["sanity", "eval", "production", "capstone"]
    order = ["sanity", "eval", "production", "capstone"]
    chosen = set(raw)
    return [item for item in order if item in chosen]


def summarize_overall(gates: List[GateResult], strict_skips: bool) -> str:
    has_fail = any(g.status == "FAIL" for g in gates)
    has_skip = any(g.status == "SKIPPED" for g in gates)
    if has_fail:
        return "FAIL"
    if has_skip and strict_skips:
        return "FAIL"
    if has_skip:
        return "PASS_WITH_SKIPS"
    return "PASS"


def main() -> int:
    args = parse_args()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    gates_to_run = selected_gates(args.gates)
    gate_results: List[GateResult] = []

    for gate_name in gates_to_run:
        if gate_name == "sanity":
            gate_results.append(run_sanity_gate(args.timeout_seconds))
        elif gate_name == "eval":
            gate_results.append(run_eval_gate(args.timeout_seconds))
        elif gate_name == "production":
            gate_results.append(run_production_gate(args.timeout_seconds))
        elif gate_name == "capstone":
            gate_results.append(
                run_capstone_gate(
                    args.timeout_seconds,
                    ollama_host=args.ollama_host,
                    build_capstone_index=args.build_capstone_index,
                )
            )

    overall_status = summarize_overall(gate_results, args.strict_skips)

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "repo_root": str(REPO_ROOT),
        "overall_status": overall_status,
        "strict_skips": args.strict_skips,
        "gates_requested": gates_to_run,
        "gates": [asdict(g) for g in gate_results],
    }

    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("Interview Readiness Gate Report")
    print("overall_status:", overall_status)
    print("report:", out_path)
    for gate in gate_results:
        suffix = f" ({gate.reason})" if gate.reason else ""
        print(f"- {gate.name}: {gate.status}{suffix}")

    return 0 if overall_status != "FAIL" else 1


if __name__ == "__main__":
    raise SystemExit(main())
