#!/usr/bin/env python3
"""Validate lab outputs, checkoff artifacts, and schema compliance."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
import sys
from typing import Dict, List

from lab_utils import (
    REPO_ROOT,
    discover_manifest_paths,
    dump_json,
    load_json,
    load_manifest_by_lab_id,
    validate_checkoff,
    validate_manifest,
)


@dataclass
class ArtifactStatus:
    path: str
    kind: str
    exists: bool
    non_empty: bool


@dataclass
class LabCheckResult:
    lab_id: str
    title: str
    passed: bool
    manifest_valid: bool
    checkoff_valid: bool
    checkoff_status: str
    errors: List[str]
    artifacts: List[ArtifactStatus]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate one or all labs")
    parser.add_argument("--lab", help="Lab ID, e.g. L01")
    parser.add_argument("--all", action="store_true", help="Validate all labs")
    parser.add_argument("--require-pass", action="store_true", help="Require checkoff status=pass")
    parser.add_argument(
        "--schema-only",
        action="store_true",
        help="Validate manifest/checkoff schemas without enforcing artifact existence",
    )
    parser.add_argument("--out", default=None, help="Path for JSON report")
    return parser.parse_args()


def resolve_targets(args: argparse.Namespace) -> List[Path]:
    if args.all:
        return discover_manifest_paths()
    if args.lab:
        path, _ = load_manifest_by_lab_id(args.lab)
        return [path]
    raise ValueError("Specify --lab LXX or --all")


def check_manifest(path: Path, require_pass: bool, schema_only: bool) -> LabCheckResult:
    manifest = load_json(path)
    manifest_validation = validate_manifest(manifest)
    errors: List[str] = []
    if not manifest_validation.ok:
        errors.extend([f"manifest: {e}" for e in manifest_validation.errors])

    artifacts: List[ArtifactStatus] = []
    for output in manifest.get("required_outputs", []):
        file_path = REPO_ROOT / output["path"]
        exists = file_path.exists()
        non_empty = exists and file_path.stat().st_size > 0
        artifacts.append(
            ArtifactStatus(
                path=output["path"],
                kind=output["kind"],
                exists=exists,
                non_empty=non_empty,
            )
        )

        if not schema_only and not exists:
            errors.append(f"missing artifact: {output['path']}")
        elif not schema_only and output["kind"] != "checkoff" and not non_empty:
            errors.append(f"artifact is empty: {output['path']}")

    checkoff_paths = [a.path for a in artifacts if a.kind == "checkoff"]
    checkoff_status = "missing"
    checkoff_valid = False
    if checkoff_paths:
        checkoff_path = REPO_ROOT / checkoff_paths[0]
        if checkoff_path.exists():
            checkoff_data = load_json(checkoff_path)
            checkoff_status = str(checkoff_data.get("status", "missing"))
            checkoff_validation = validate_checkoff(checkoff_data)
            checkoff_valid = checkoff_validation.ok
            if not checkoff_validation.ok:
                errors.extend([f"checkoff: {e}" for e in checkoff_validation.errors])
            if require_pass and checkoff_status != "pass":
                errors.append(f"checkoff status is '{checkoff_status}', require 'pass'")
        elif not schema_only:
            errors.append(f"missing checkoff file: {checkoff_path}")

    result = LabCheckResult(
        lab_id=manifest.get("lab_id", path.parent.name),
        title=manifest.get("title", ""),
        passed=len(errors) == 0,
        manifest_valid=manifest_validation.ok,
        checkoff_valid=checkoff_valid,
        checkoff_status=checkoff_status,
        errors=errors,
        artifacts=artifacts,
    )
    return result


def main() -> int:
    args = parse_args()
    try:
        targets = resolve_targets(args)
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    results = [check_manifest(path, args.require_pass, args.schema_only) for path in targets]
    failed = [r for r in results if not r.passed]

    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{result.lab_id}: {status} (checkoff={result.checkoff_status})")
        if result.errors:
            for err in result.errors:
                print(f"  - {err}")

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "checked_count": len(results),
        "failed_count": len(failed),
        "results": [
            {
                **asdict(r),
                "artifacts": [asdict(a) for a in r.artifacts],
            }
            for r in results
        ],
    }

    if args.out:
        out_path = Path(args.out)
    else:
        out_path = (
            REPO_ROOT / "labs" / "results" / "check_all_report.json"
            if len(results) > 1
            else REPO_ROOT / "labs" / "results" / results[0].lab_id / "check_report.json"
        )

    dump_json(out_path, report)
    print(f"Report: {out_path}")

    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
