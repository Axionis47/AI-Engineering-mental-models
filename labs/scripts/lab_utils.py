#!/usr/bin/env python3
"""Utilities for lab manifests, checkoffs, and schema validation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Tuple


REPO_ROOT = Path(__file__).resolve().parents[2]
LABS_ROOT = REPO_ROOT / "labs"
LAB_MANIFEST_SCHEMA_PATH = LABS_ROOT / "lab_manifest.schema.json"
LAB_CHECKOFF_SCHEMA_PATH = LABS_ROOT / "checkoff.schema.json"


@dataclass
class ValidationResult:
    ok: bool
    errors: List[str]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def dump_json(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def discover_manifest_paths() -> List[Path]:
    return sorted(LABS_ROOT.glob("L*/manifest.json"))


def load_manifest_by_lab_id(lab_id: str) -> Tuple[Path, Dict[str, Any]]:
    for path in discover_manifest_paths():
        data = load_json(path)
        if data.get("lab_id") == lab_id:
            return path, data
    raise FileNotFoundError(f"No manifest found for lab_id={lab_id}")


def manifest_id_from_path(path: Path) -> str:
    try:
        data = load_json(path)
    except Exception:
        return path.parent.name.split("-", 1)[0]
    return str(data.get("lab_id", path.parent.name.split("-", 1)[0]))


def expected_checkoff_path(manifest: Dict[str, Any]) -> Path:
    for output in manifest.get("required_outputs", []):
        if output.get("kind") == "checkoff":
            return REPO_ROOT / output["path"]
    return REPO_ROOT / "labs" / "results" / manifest["lab_id"] / "checkoff.json"


def build_checkoff_stub(manifest: Dict[str, Any], status: str = "in_progress") -> Dict[str, Any]:
    artifacts = []
    for output in manifest.get("required_outputs", []):
        p = REPO_ROOT / output["path"]
        artifacts.append(
            {
                "path": output["path"],
                "exists": p.exists(),
                "notes": output.get("description", ""),
            }
        )

    return {
        "lab_id": manifest["lab_id"],
        "status": status,
        "artifacts": artifacts,
        "metrics": {},
        "review_notes": "",
        "timestamp": utc_now_iso(),
    }


def _manual_validate_manifest(data: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    required_fields = [
        "lab_id",
        "title",
        "duration_min",
        "prereqs",
        "commands",
        "required_outputs",
        "pass_criteria",
    ]
    for field in required_fields:
        if field not in data:
            errors.append(f"missing required field: {field}")

    lab_id = data.get("lab_id")
    if isinstance(lab_id, str):
        if lab_id not in {f"L{n:02d}" for n in range(1, 12)}:
            errors.append(f"invalid lab_id: {lab_id}")
    else:
        errors.append("lab_id must be a string")

    duration_min = data.get("duration_min")
    if duration_min != 90:
        errors.append("duration_min must be exactly 90")

    commands = data.get("commands")
    if not isinstance(commands, list) or not commands:
        errors.append("commands must be a non-empty list")
    else:
        for i, cmd in enumerate(commands):
            if not isinstance(cmd, dict):
                errors.append(f"commands[{i}] must be an object")
                continue
            if not cmd.get("name"):
                errors.append(f"commands[{i}].name is required")
            if not cmd.get("run"):
                errors.append(f"commands[{i}].run is required")

    outputs = data.get("required_outputs")
    if not isinstance(outputs, list) or len(outputs) < 2:
        errors.append("required_outputs must contain at least 2 items")
    else:
        checkoff_count = 0
        for i, out in enumerate(outputs):
            if not isinstance(out, dict):
                errors.append(f"required_outputs[{i}] must be an object")
                continue
            if not out.get("path"):
                errors.append(f"required_outputs[{i}].path is required")
            kind = out.get("kind")
            if kind not in {"evidence", "checkoff", "report", "spec"}:
                errors.append(
                    f"required_outputs[{i}].kind must be one of evidence/checkoff/report/spec"
                )
            if kind == "checkoff":
                checkoff_count += 1
        if checkoff_count != 1:
            errors.append("required_outputs must include exactly one checkoff artifact")

    pass_criteria = data.get("pass_criteria")
    if not isinstance(pass_criteria, list) or not pass_criteria:
        errors.append("pass_criteria must be a non-empty list")

    prereqs = data.get("prereqs")
    if not isinstance(prereqs, list):
        errors.append("prereqs must be a list")

    return errors


def _manual_validate_checkoff(data: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    required_fields = [
        "lab_id",
        "status",
        "artifacts",
        "metrics",
        "review_notes",
        "timestamp",
    ]
    for field in required_fields:
        if field not in data:
            errors.append(f"missing required field: {field}")

    lab_id = data.get("lab_id")
    if isinstance(lab_id, str):
        if lab_id not in {f"L{n:02d}" for n in range(1, 12)}:
            errors.append(f"invalid lab_id: {lab_id}")
    else:
        errors.append("lab_id must be a string")

    if data.get("status") not in {"not_started", "in_progress", "pass", "fail", "blocked"}:
        errors.append("status must be one of not_started/in_progress/pass/fail/blocked")

    artifacts = data.get("artifacts")
    if not isinstance(artifacts, list):
        errors.append("artifacts must be a list")
    else:
        for i, artifact in enumerate(artifacts):
            if not isinstance(artifact, dict):
                errors.append(f"artifacts[{i}] must be an object")
                continue
            if "path" not in artifact:
                errors.append(f"artifacts[{i}].path is required")
            if "exists" not in artifact or not isinstance(artifact.get("exists"), bool):
                errors.append(f"artifacts[{i}].exists must be a boolean")

    metrics = data.get("metrics")
    if not isinstance(metrics, dict):
        errors.append("metrics must be an object")

    if not isinstance(data.get("review_notes"), str):
        errors.append("review_notes must be a string")

    if not isinstance(data.get("timestamp"), str) or not data.get("timestamp"):
        errors.append("timestamp must be a non-empty string")

    return errors


def _jsonschema_errors(data: Dict[str, Any], schema_path: Path) -> List[str]:
    try:
        import jsonschema
    except Exception:
        return []

    try:
        schema = load_json(schema_path)
        validator = jsonschema.Draft202012Validator(schema)
        return sorted([e.message for e in validator.iter_errors(data)])
    except Exception as exc:
        return [f"jsonschema validation failed: {exc}"]


def validate_manifest(data: Dict[str, Any]) -> ValidationResult:
    errors = []
    errors.extend(_manual_validate_manifest(data))
    errors.extend(_jsonschema_errors(data, LAB_MANIFEST_SCHEMA_PATH))
    unique = sorted(set(errors))
    return ValidationResult(ok=not unique, errors=unique)


def validate_checkoff(data: Dict[str, Any]) -> ValidationResult:
    errors = []
    errors.extend(_manual_validate_checkoff(data))
    errors.extend(_jsonschema_errors(data, LAB_CHECKOFF_SCHEMA_PATH))
    unique = sorted(set(errors))
    return ValidationResult(ok=not unique, errors=unique)
