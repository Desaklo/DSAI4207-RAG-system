#!/usr/bin/env python3
"""Run the official grid: dense, junk off, three chunk sizes, k in {0,1,2,4,8}.

Reads configs/official_grid.json and calls src/run_experiment.py once per chunk size.
Temperature is not a CLI flag. src/run_experiment.py always sends temperature 0.
The runner stops if the config asks for any other temperature.

Usage (from the repo root, or any cwd):
    python scripts/run_official_grid.py --dry-run
    python scripts/run_official_grid.py --fresh
"""

from __future__ import annotations

import argparse
import json
import shlex
import subprocess
import sys
from pathlib import Path

from official_config import ROOT, display_path, load_official_config, repo_path


def build_command(cfg: dict, spec: dict, *, dry_run: bool) -> list[str]:
    """Argv for one corpus. Junk off means the --junk flag is left out."""
    cmd = [
        sys.executable,
        str(ROOT / "src" / "run_experiment.py"),
        "--retrieval",
        cfg["retrieval"],
        "--model",
        cfg["model"],
        "--k",
        *[str(k) for k in cfg["k"]],
        "--questions",
        cfg["questions"],
        "--out",
        cfg["runs"],
    ]
    flag = spec.get("cli_chunk_size")
    if flag:
        cmd.extend(["--chunk-size", flag])
    if cfg["junk"]:
        cmd.append("--junk")
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def format_command(cmd: list[str]) -> str:
    shown = ["python", "src/run_experiment.py", *cmd[2:]]
    return shlex.join(shown)


def check_indexes(cfg: dict) -> None:
    expected = cfg["embed_model"]
    for spec in cfg["chunk_sizes"]:
        info_path = repo_path(spec["index_dir"]) / "index_info.json"
        if not info_path.is_file():
            raise SystemExit(f"ERROR: missing index info {info_path}")
        info = json.loads(info_path.read_text(encoding="utf-8"))
        got = info.get("embed_model")
        if got != expected:
            raise SystemExit(
                f"ERROR: {info_path} embed_model is {got!r}; "
                f"config expects {expected!r}"
            )


def fresh_runs(cfg: dict) -> None:
    """Delete the configured runs file. Only a file inside results/."""
    out = repo_path(cfg["runs"]).resolve()
    results = (ROOT / "results").resolve()
    if results not in out.parents:
        raise SystemExit(
            f"ERROR: refusing to delete {out}. "
            "--fresh only removes a file inside results/"
        )
    if out.is_file():
        out.unlink()
        print(f"Removed {out.relative_to(ROOT.resolve())}")
    elif out.exists():
        raise SystemExit(f"ERROR: refusing to delete non-file {out}")


def run_grid(cfg: dict, *, dry_run: bool, fresh: bool) -> int:
    print(f"Config: {display_path(cfg['_path'])}")
    print(
        f"Grid: retrieval={cfg['retrieval']} junk={cfg['junk']} "
        f"temperature={cfg['temperature']} model={cfg['model']} "
        f"k={cfg['k']} embed_model={cfg['embed_model']}"
    )
    print(
        "Temperature is sent by src/run_experiment.py (hardcoded 0). "
        f"Chat endpoint comes from ${cfg.get('api_base_url_env', 'OPENAI_BASE_URL')} "
        f"in .env (example {cfg.get('api_base_url', 'https://api.x.ai/v1')})."
    )
    check_indexes(cfg)
    questions_path = repo_path(cfg["questions"])
    if not questions_path.is_file():
        raise SystemExit(f"ERROR: missing questions file {questions_path}")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    if isinstance(questions, dict) and "questions" in questions:
        n_questions = len(questions["questions"])
    else:
        n_questions = len(questions)
    n_calls = n_questions * len(cfg["k"]) * len(cfg["chunk_sizes"])
    if dry_run:
        print("Dry-run: retrieve only, no API calls, runs file is not written.")
        if fresh:
            print("Dry-run does not write the runs file; --fresh left it untouched.")
    else:
        print(f"Full grid writes about {n_calls} answer rows into {cfg['runs']} (append).")
        if fresh:
            fresh_runs(cfg)
        else:
            print("Pass --fresh to delete that file before the first corpus.")

    for spec in cfg["chunk_sizes"]:
        cmd = build_command(cfg, spec, dry_run=dry_run)
        print("\n" + "=" * 72)
        print(f"chunk_size={spec['name']}  index={spec['index_dir']}", flush=True)
        print(format_command(cmd), flush=True)
        completed = subprocess.run(cmd, cwd=ROOT)
        if completed.returncode != 0:
            print(
                f"Grid stopped on chunk_size={spec['name']} "
                f"(exit {completed.returncode}).",
                file=sys.stderr,
            )
            return completed.returncode
    print("\nOfficial grid finished.")
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the official DSAI 4207 grid via src/run_experiment.py"
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Grid config JSON (default: configs/official_grid.json)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Forward --dry-run (retrieve a sample; no API calls)",
    )
    parser.add_argument(
        "--fresh",
        action="store_true",
        help="Delete results/runs.jsonl before a full run so rows are not appended twice",
    )
    args = parser.parse_args()
    try:
        cfg = load_official_config(args.config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)
    sys.exit(run_grid(cfg, dry_run=args.dry_run, fresh=args.fresh))


if __name__ == "__main__":
    main()
