#!/usr/bin/env python3
"""Build the claim-level marking sheet by calling src/marking_template.py.

Paths default to configs/official_grid.json (results/runs.jsonl → results/marking_sheet.csv).
The sheet is empty of human labels until the team fills the label column.
This does not invent a sheet when the runs log is missing.

Usage:
    python scripts/build_marking_sheet.py
    python scripts/build_marking_sheet.py --runs results/runs.jsonl --out results/marking_sheet.csv
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from official_config import ROOT, display_path, load_official_config, repo_path


def as_cwd_path(path: Path) -> str:
    """Path the child process can open with cwd=repo root."""
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(ROOT.resolve()))
    except ValueError:
        return str(resolved)


def build_command(runs: Path, out: Path) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "src" / "marking_template.py"),
        "--runs",
        as_cwd_path(runs),
        "--out",
        as_cwd_path(out),
    ]


def format_command(cmd: list[str]) -> str:
    shown = ["python", "src/marking_template.py", *cmd[2:]]
    return shlex.join(shown)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Export a marking sheet via src/marking_template.py"
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--runs", type=Path, default=None, help="Override runs jsonl")
    parser.add_argument("--out", type=Path, default=None, help="Override marking CSV")
    args = parser.parse_args()
    try:
        cfg = load_official_config(args.config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    runs = args.runs if args.runs is not None else repo_path(cfg["runs"])
    out = args.out if args.out is not None else repo_path(cfg["marking_sheet"])
    if not runs.is_absolute():
        runs = ROOT / runs
    if not out.is_absolute():
        out = ROOT / out

    cmd = build_command(runs, out)
    print(f"Config: {display_path(cfg['_path'])}", flush=True)
    print(format_command(cmd), flush=True)
    completed = subprocess.run(cmd, cwd=ROOT)
    if completed.returncode != 0:
        sys.exit(completed.returncode)
    print(
        "Fill column 'label' with: supported | unsupported | abstention "
        "(mark against PASSED chunks only). Then: "
        "python scripts/compute_unsupported_rates.py"
    )


if __name__ == "__main__":
    main()
