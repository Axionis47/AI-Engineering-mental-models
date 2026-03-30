#!/usr/bin/env python3
"""Program-level gate for the full 11-lab curriculum."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path
import subprocess
import sys
from typing import Dict, List

from lab_utils import (
    REPO_ROOT,
    discover_manifest_paths,
    dump_json,
    load_json,
    validate_checkoff,
    validate_manifest,
)


DEFAULT_CRITICAL = ["L01", "L05", "L07", "L08", "L10", "L11"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run program-level pass/fail gate")
    parser.add_argument(
        "--critical-labs",
        default=",".join(DEFAULT_CRITICAL),
        help="Comma-separated critical lab IDs",
    )
    parser.add_argument(
        "--include-capstone-readiness",
        action="store_true",
        help="Use full readiness gates (includes capstone gate)",
    )
    parser.add_argument(
        "--strict-readiness-skips",
        action="store_true",
        help="Treat PASS_WITH_SKIPS readiness status as failure",
    )
    parser.add_argument(
        "--allow-incomplete-noncritical",
        action="store_true",
        help="Allow non-critical labs to be non-pass while still passing the program gate",
    )
    parser.add_argument(
        "--skip-readiness",
        action="store_true",
        help="Skip interview-prep readiness gate integration",
    )
    parser.add_argument(
        "--out",
        default=str(REPO_ROOT / "labs" / "results" / "program_gate_report.json"),
        help="Program gate report path",
    )
    return parser.parse_args()


def run_readiness_gate(include_capstone: bool) -> Dict[str, str]:
    report_path = REPO_ROOT / "labs" / "results" / "readiness_report.json"
    gates = ["all"] if include_capstone else ["sanity", "eval", "production"]
    cmd = [
        "python3",
        "interview-prep/run_readiness_gates.py",
        "--gates",
        *gates,
        "--out",
        str(report_path),
    ]

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), text=True, capture_output=True)
    if not report_path.exists():
        return {
            "status": "FAIL",
            "green": "false",
            "reason": "readiness report missing",
            "stdout_tail": "\n".join(proc.stdout.strip().splitlines()[-10:]),
            "stderr_tail": "\n".join(proc.stderr.strip().splitlines()[-10:]),
        }

    data = load_json(report_path)
    status = data.get("overall_status", "FAIL")
    return {
        "status": str(status),
        "green": "unknown",
        "reason": "",
        "report": str(report_path),
    }


def collect_lab_statuses() -> List[Dict[str, str]]:
    statuses: List[Dict[str, str]] = []
    for manifest_path in discover_manifest_paths():
        manifest = load_json(manifest_path)
        manifest_validation = validate_manifest(manifest)
        lab_id = str(manifest.get("lab_id", manifest_path.parent.name))

        if not manifest_validation.ok:
            statuses.append(
                {
                    "lab_id": lab_id,
                    "status": "invalid_manifest",
                    "reason": "; ".join(manifest_validation.errors),
                }
            )
            continue

        checkoff_path = None
        for output in manifest.get("required_outputs", []):
            if output.get("kind") == "checkoff":
                checkoff_path = REPO_ROOT / output["path"]
                break

        if checkoff_path is None:
            statuses.append(
                {
                    "lab_id": lab_id,
                    "status": "invalid_manifest",
                    "reason": "missing checkoff output definition",
                }
            )
            continue

        if not checkoff_path.exists():
            statuses.append(
                {
                    "lab_id": lab_id,
                    "status": "missing",
                    "reason": f"missing checkoff: {checkoff_path}",
                }
            )
            continue

        checkoff_data = load_json(checkoff_path)
        checkoff_validation = validate_checkoff(checkoff_data)
        if not checkoff_validation.ok:
            statuses.append(
                {
                    "lab_id": lab_id,
                    "status": "invalid_checkoff",
                    "reason": "; ".join(checkoff_validation.errors),
                }
            )
            continue

        statuses.append(
            {
                "lab_id": lab_id,
                "status": str(checkoff_data.get("status", "missing")),
                "reason": "",
            }
        )

    return sorted(statuses, key=lambda x: x["lab_id"])


def main() -> int:
    args = parse_args()
    critical_labs = [x.strip() for x in args.critical_labs.split(",") if x.strip()]

    readiness_status: Dict[str, str] = {
        "status": "SKIPPED",
        "green": "true",
        "reason": "--skip-readiness set",
    }

    if not args.skip_readiness:
        readiness_status = run_readiness_gate(args.include_capstone_readiness)
        readiness_value = readiness_status["status"]
        if readiness_value == "PASS":
            readiness_green = True
        elif readiness_value == "PASS_WITH_SKIPS":
            readiness_green = not args.strict_readiness_skips
        else:
            readiness_green = False
        readiness_status["green"] = "true" if readiness_green else "false"
    else:
        readiness_green = True

    lab_statuses = collect_lab_statuses()
    labs_passed = [entry["lab_id"] for entry in lab_statuses if entry["status"] == "pass"]

    labs_failed: List[Dict[str, str]] = []
    for entry in lab_statuses:
        if entry["status"] == "pass":
            continue
        labs_failed.append({
            "lab_id": entry["lab_id"],
            "status": entry["status"],
            "reason": entry["reason"],
        })

    critical_failures = [entry for entry in lab_statuses if entry["lab_id"] in critical_labs and entry["status"] != "pass"]
    noncritical_failures = [
        entry
        for entry in lab_statuses
        if entry["lab_id"] not in critical_labs and entry["status"] != "pass"
    ]
    critical_blocked = [entry for entry in critical_failures if entry["status"] == "blocked"]

    if not readiness_green:
        overall_status = "FAIL"
    elif critical_blocked and len(critical_blocked) == len(critical_failures):
        overall_status = "BLOCKED"
    elif critical_failures:
        overall_status = "FAIL"
    elif noncritical_failures and not args.allow_incomplete_noncritical:
        overall_status = "FAIL"
    elif noncritical_failures and args.allow_incomplete_noncritical:
        overall_status = "PASS_WITH_WARNINGS"
    else:
        overall_status = "PASS"

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "critical_labs": critical_labs,
        "labs_passed": labs_passed,
        "labs_failed": labs_failed,
        "gates_status": {
            "readiness": readiness_status,
            "readiness_green": readiness_green,
        },
        "overall_status": overall_status,
        "lab_statuses": lab_statuses,
    }

    out_path = Path(args.out)
    dump_json(out_path, report)

    print("Program Gate Report")
    print("overall_status:", overall_status)
    print("report:", out_path)
    print("labs_passed:", len(labs_passed))
    print("labs_failed:", len(labs_failed))

    return 0 if overall_status == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
