#!/usr/bin/env python3
"""
Run repo scripts in a cwd-safe way.

Many examples assume execution from the script's own directory because they
read/write relative paths like `results/...`. This helper keeps commands stable.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a script from its own directory or run a Python module.")
    parser.add_argument(
        "target",
        help="Script path relative to repo root (example: phase-01-foundations/01-tokenization/naive_tokenizer.py)",
    )
    parser.add_argument(
        "target_args",
        nargs=argparse.REMAINDER,
        help="Arguments passed through to the target script/module. Prefix with '--' if needed.",
    )
    parser.add_argument(
        "--as-module",
        action="store_true",
        help="Treat target as a Python module name and run with `python -m` from repo root.",
    )
    return parser.parse_args()


def normalize_passthrough_args(raw_args: list[str]) -> list[str]:
    if raw_args and raw_args[0] == "--":
        return raw_args[1:]
    return raw_args


def run_script(target: str, passthrough: list[str]) -> int:
    target_path = Path(target)
    if not target_path.is_absolute():
        target_path = (REPO_ROOT / target_path).resolve()

    if not target_path.exists():
        print(f"ERROR: target does not exist: {target_path}", file=sys.stderr)
        return 2
    if target_path.suffix != ".py":
        print(f"ERROR: expected a .py script, got: {target_path}", file=sys.stderr)
        return 2

    cmd = [sys.executable, target_path.name, *passthrough]
    print(f"[run_module] cwd={target_path.parent}")
    print(f"[run_module] cmd={' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=target_path.parent)
    return int(completed.returncode)


def run_python_module(module_name: str, passthrough: list[str]) -> int:
    cmd = [sys.executable, "-m", module_name, *passthrough]
    print(f"[run_module] cwd={REPO_ROOT}")
    print(f"[run_module] cmd={' '.join(cmd)}")
    completed = subprocess.run(cmd, cwd=REPO_ROOT)
    return int(completed.returncode)


def main() -> int:
    args = parse_args()
    passthrough = normalize_passthrough_args(args.target_args)

    if args.as_module:
        return run_python_module(args.target, passthrough)
    return run_script(args.target, passthrough)


if __name__ == "__main__":
    raise SystemExit(main())
