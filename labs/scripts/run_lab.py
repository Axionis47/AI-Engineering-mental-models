#!/usr/bin/env python3
"""Run lab manifests and materialize required artifacts."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any, Dict, List

from lab_utils import (
    REPO_ROOT,
    build_checkoff_stub,
    dump_json,
    expected_checkoff_path,
    load_manifest_by_lab_id,
    load_json,
    utc_now_iso,
    validate_manifest,
    validate_checkoff,
)


@dataclass
class StepResult:
    name: str
    command: str
    cwd: str
    optional: bool
    returncode: int
    duration_s: float
    passed: bool
    stdout_tail: str
    stderr_tail: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a lab by lab_id")
    parser.add_argument("--lab", required=True, help="Lab ID, e.g. L01")
    parser.add_argument("--timeout-seconds", type=int, default=300)
    parser.add_argument("--dry-run", action="store_true", help="Validate manifest and print commands only")
    parser.add_argument("--mark-pass", action="store_true", help="Mark checkoff status as pass after successful execution")
    parser.add_argument(
        "--no-placeholders",
        action="store_true",
        help="Do not auto-create missing required outputs",
    )
    return parser.parse_args()


def tail(text: str, lines: int = 25) -> str:
    parts = (text or "").strip().splitlines()
    if not parts:
        return ""
    return "\n".join(parts[-lines:])


def create_placeholder(path: Path, kind: str, lab_id: str, title: str, description: str = "") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        return

    suffix = path.suffix.lower()
    if suffix == ".md":
        body = (
            f"# {lab_id} Evidence Placeholder\n\n"
            f"- Lab: {title}\n"
            f"- Artifact: `{path.name}`\n"
            f"- Description: {description or 'Fill this with your lab evidence.'}\n\n"
            "## Notes\n\n"
            "- Add measured observations\n"
            "- Add one failure mode and mitigation\n"
        )
        path.write_text(body, encoding="utf-8")
    elif suffix == ".json":
        path.write_text("{}\n", encoding="utf-8")
    else:
        path.write_text("\n", encoding="utf-8")


def run_step(step: Dict[str, Any], default_timeout: int) -> StepResult:
    command = step["run"]
    cwd = (REPO_ROOT / step.get("cwd", ".")).resolve()
    optional = bool(step.get("optional", False))
    timeout = int(step.get("timeout_s") or default_timeout)

    start = time.perf_counter()
    try:
        proc = subprocess.run(
            shlex.split(command),
            cwd=str(cwd),
            text=True,
            capture_output=True,
            timeout=timeout,
            env=None,
        )
        returncode = int(proc.returncode)
        stdout = proc.stdout
        stderr = proc.stderr
    except subprocess.TimeoutExpired as exc:
        returncode = 124
        stdout = (exc.stdout or "")
        stderr = ((exc.stderr or "") + f"\n[timeout] exceeded {timeout}s")

    duration = round(time.perf_counter() - start, 3)
    passed = returncode == 0 or optional
    return StepResult(
        name=step.get("name", command),
        command=command,
        cwd=str(cwd),
        optional=optional,
        returncode=returncode,
        duration_s=duration,
        passed=passed,
        stdout_tail=tail(stdout),
        stderr_tail=tail(stderr),
    )


def refresh_checkoff_artifacts(checkoff: Dict[str, Any]) -> Dict[str, Any]:
    for artifact in checkoff.get("artifacts", []):
        path = REPO_ROOT / artifact.get("path", "")
        artifact["exists"] = path.exists()
    checkoff["timestamp"] = utc_now_iso()
    return checkoff


def main() -> int:
    args = parse_args()

    try:
        manifest_path, manifest = load_manifest_by_lab_id(args.lab)
    except FileNotFoundError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    validation = validate_manifest(manifest)
    if not validation.ok:
        print("ERROR: Manifest validation failed:")
        for err in validation.errors:
            print(f"- {err}")
        return 2

    lab_id = manifest["lab_id"]
    title = manifest["title"]

    print(f"Lab: {lab_id} - {title}")
    print(f"Manifest: {manifest_path}")

    if args.dry_run:
        print("\nDry run command plan:")
        for i, cmd in enumerate(manifest["commands"], start=1):
            marker = "(optional)" if cmd.get("optional") else ""
            print(f"{i}. {cmd['run']} {marker}".rstrip())
        return 0

    steps: List[StepResult] = []
    for cmd in manifest["commands"]:
        print(f"\n[run] {cmd['name']}")
        step_result = run_step(cmd, args.timeout_seconds)
        steps.append(step_result)
        status = "PASS" if step_result.passed else "FAIL"
        optional_marker = " (optional)" if step_result.optional else ""
        print(
            f"[{status}] rc={step_result.returncode} t={step_result.duration_s}s{optional_marker}: {step_result.command}"
        )

    hard_failures = [s for s in steps if s.returncode != 0 and not s.optional]

    if not args.no_placeholders:
        for output in manifest["required_outputs"]:
            output_path = REPO_ROOT / output["path"]
            if output.get("kind") == "checkoff":
                continue
            create_placeholder(
                output_path,
                output.get("kind", "evidence"),
                lab_id,
                title,
                output.get("description", ""),
            )

    checkoff_path = expected_checkoff_path(manifest)
    if checkoff_path.exists():
        checkoff_data = load_json(checkoff_path)
    else:
        base_status = "fail" if hard_failures else "in_progress"
        checkoff_data = build_checkoff_stub(manifest, status=base_status)

    checkoff_data = refresh_checkoff_artifacts(checkoff_data)
    if hard_failures:
        checkoff_data["status"] = "fail"
    elif args.mark_pass:
        checkoff_data["status"] = "pass"
    elif checkoff_data.get("status") == "not_started":
        checkoff_data["status"] = "in_progress"

    checkoff_validation = validate_checkoff(checkoff_data)
    if not checkoff_validation.ok:
        print("WARNING: checkoff payload has validation issues:")
        for err in checkoff_validation.errors:
            print(f"- {err}")

    dump_json(checkoff_path, checkoff_data)

    report = {
        "lab_id": lab_id,
        "title": title,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "hard_failure_count": len(hard_failures),
        "steps": [asdict(step) for step in steps],
        "checkoff_path": str(checkoff_path),
    }

    report_path = REPO_ROOT / "labs" / "results" / lab_id / "run_report.json"
    dump_json(report_path, report)
    print(f"\nRun report: {report_path}")
    print(f"Checkoff: {checkoff_path}")

    if hard_failures:
        print(f"\nLab {lab_id} finished with {len(hard_failures)} required command failure(s).")
        return 1

    print(f"\nLab {lab_id} execution completed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
