#!/usr/bin/env python3
"""Load configs/official_grid.json for the official-grid scripts."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "configs" / "official_grid.json"
RETRIEVAL_MODES = ("dense", "bm25")
CLI_CHUNK_SIZES = ("small", "large")


def load_official_config(path: Path | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG
    if not cfg_path.is_absolute():
        cfg_path = ROOT / cfg_path
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{cfg_path} must be a JSON object")
    data["_path"] = cfg_path
    _validate(data)
    return data


def repo_path(rel: str) -> Path:
    path = Path(rel)
    if path.is_absolute():
        return path
    return ROOT / path


def display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT.resolve()))
    except ValueError:
        return str(path)


def _validate(cfg: dict) -> None:
    retrieval = cfg.get("retrieval")
    if retrieval not in RETRIEVAL_MODES:
        raise ValueError(f"retrieval must be one of {RETRIEVAL_MODES}")
    if not isinstance(cfg.get("junk"), bool):
        raise ValueError("junk must be true or false")
    if cfg.get("temperature") != 0:
        raise ValueError(
            "temperature must be 0. src/run_experiment.py always sends "
            "temperature 0 and has no --temperature flag."
        )
    model = cfg.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ValueError("model must be a non-empty string")
    k_values = cfg.get("k")
    if (
        not isinstance(k_values, list)
        or not k_values
        or not all(isinstance(v, int) and not isinstance(v, bool) for v in k_values)
    ):
        raise ValueError("k must be a non-empty list of integers")
    sizes = cfg.get("chunk_sizes")
    if not isinstance(sizes, list) or not sizes:
        raise ValueError("chunk_sizes must be a non-empty list")
    names: list[str] = []
    for spec in sizes:
        if not isinstance(spec, dict):
            raise ValueError("each chunk_sizes entry must be an object")
        name = spec.get("name")
        if not isinstance(name, str) or not name.strip():
            raise ValueError("each chunk size needs a name")
        if "cli_chunk_size" not in spec:
            raise ValueError(f"{name} needs cli_chunk_size (null, small, or large)")
        flag = spec.get("cli_chunk_size")
        if flag is not None and flag not in CLI_CHUNK_SIZES:
            raise ValueError(
                f"cli_chunk_size for {name} must be null, small, or large"
            )
        index_dir = spec.get("index_dir")
        if not isinstance(index_dir, str) or not index_dir.strip():
            raise ValueError(f"{name} needs index_dir")
        names.append(name)
    if len(names) != len(set(names)):
        raise ValueError("chunk size names must be unique")
    blank = cfg.get("blank_chunk_size_name")
    if blank not in names:
        raise ValueError("blank_chunk_size_name must match a chunk size name")
    for key in (
        "questions",
        "runs",
        "marking_sheet",
        "official_marking_sheet",
        "embed_model",
    ):
        value = cfg.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{key} must be a non-empty string")
    labels = cfg.get("labels")
    if labels != ["supported", "unsupported", "abstention"]:
        raise ValueError(
            "labels must be ['supported', 'unsupported', 'abstention']"
        )
