#!/usr/bin/env python3
"""Compute unsupported-claim rates from a filled marking sheet.

Reads a marking CSV (label column: supported, unsupported, abstention).
Empty labels are skipped. A blank chunk_size cell is the original corpus
(see blank_chunk_size_name in configs/official_grid.json).

The published table is this script run on
results/marking_sheet_fully_labeled.csv. A blank chunk_size is original.
results/demo_curve.json is a demo-UI placeholder, not these rates.
The raw runs.jsonl is not in this repo. results/marking_sheet.csv is where
a new build writes its own sheet; it is not the checked-in official file.

Usage:
    python scripts/compute_unsupported_rates.py --sheet results/marking_sheet_fully_labeled.csv
    python scripts/compute_unsupported_rates.py
    python scripts/compute_unsupported_rates.py --sheet path/to/sheet.csv --out /tmp/rates.json
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

from official_config import ROOT, load_official_config, repo_path

KNOWN_LABELS = ("supported", "unsupported", "abstention")
PUBLISHED_RATES = ROOT / "results" / "official_grid_rates.csv"
PUBLISHED_SUMMARY = ROOT / "results" / "official_grid_summary.json"
DEMO_CURVE = ROOT / "results" / "demo_curve.json"
PROTECTED_OUTPUTS = {
    PUBLISHED_RATES.resolve(),
    PUBLISHED_SUMMARY.resolve(),
    (ROOT / "results" / "official_grid_overall.csv").resolve(),
    DEMO_CURVE.resolve(),
}


def _published_hint(cfg: dict) -> str:
    official = cfg["official_marking_sheet"]
    blank = cfg["blank_chunk_size_name"]
    return (
        f"Official labeled sheet: {official} (blank chunk_size = {blank}). "
        "This script prints the published table from that sheet:\n"
        f"  {PUBLISHED_RATES.relative_to(ROOT)}\n"
        f"  {(ROOT / 'results' / 'official_grid_overall.csv').relative_to(ROOT)}\n"
        f"  {PUBLISHED_SUMMARY.relative_to(ROOT)}\n"
        f"{DEMO_CURVE.relative_to(ROOT)} is a demo-UI placeholder, not those rates. "
        "runs.jsonl is not in this repo."
    )


def rate(unsupported: int, total: int) -> str:
    """Three decimal places, matching results/official_grid_rates.csv."""
    if total <= 0:
        return ""
    return f"{unsupported / total:.3f}"


def percent_rate(unsupported: int, total: int) -> str:
    """Overall rate as a percent to two decimal places (19.63%)."""
    if total <= 0:
        return ""
    return f"{unsupported / total * 100:.2f}%"


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not reader.fieldnames or "label" not in reader.fieldnames or "k" not in reader.fieldnames:
            raise ValueError(
                f"{path} is not a marking sheet (expected columns include k and label)"
            )
        return list(reader)


def aggregate(
    rows: list[dict[str, str]],
    blank_chunk_size_name: str,
) -> tuple[dict[tuple[str, int, str, str], Counter[str]], Counter[str], int]:
    groups: dict[tuple[str, int, str, str], Counter[str]] = {}
    overall: Counter[str] = Counter()
    skipped_k = 0
    for row in rows:
        label = (row.get("label") or "").strip().lower()
        if not label:
            continue
        raw_k = (row.get("k") or "").strip()
        try:
            k_value = int(raw_k)
        except ValueError:
            skipped_k += 1
            continue
        raw_size = (row.get("chunk_size") or "").strip()
        chunk_size = raw_size or blank_chunk_size_name
        retrieval = (row.get("retrieval") or "").strip()
        junk = (row.get("junk") or "").strip()
        key = (chunk_size, k_value, retrieval, junk)
        bucket = groups.setdefault(key, Counter())
        bucket_label = label if label in KNOWN_LABELS else "other"
        bucket[bucket_label] += 1
        overall[bucket_label] += 1
    return groups, overall, skipped_k


def ordered_keys(
    groups: dict[tuple[str, int, str, str], Counter[str]],
    cfg: dict,
) -> list[tuple[str, int, str, str]]:
    size_order = [spec["name"] for spec in cfg["chunk_sizes"]]
    k_order = list(cfg["k"])

    def sort_key(item: tuple[str, int, str, str]) -> tuple:
        size, k_value, retrieval, junk = item
        size_rank = size_order.index(size) if size in size_order else len(size_order)
        k_rank = k_order.index(k_value) if k_value in k_order else len(k_order)
        return (size_rank, size, k_rank, k_value, retrieval, junk)

    return sorted(groups, key=sort_key)


def total_of(counts: Counter[str]) -> int:
    return sum(counts.values())


def print_table(
    groups: dict[tuple[str, int, str, str], Counter[str]],
    overall: Counter[str],
    keys: list[tuple[str, int, str, str]],
) -> None:
    header = (
        f"{'chunk_size':<12} {'k':>3} {'retrieval':<10} {'junk':<6} "
        f"{'supported':>10} {'unsupported':>12} {'abstention':>11} "
        f"{'other':>6} {'claims':>7} {'unsupported_claim_rate':>22}"
    )
    print(header)
    for key in keys:
        counts = groups[key]
        size, k_value, retrieval, junk = key
        claims = total_of(counts)
        print(
            f"{size:<12} {k_value:>3} {retrieval:<10} {junk:<6} "
            f"{counts['supported']:>10} {counts['unsupported']:>12} "
            f"{counts['abstention']:>11} {counts['other']:>6} {claims:>7} "
            f"{rate(counts['unsupported'], claims):>22}"
        )
    claims = total_of(overall)
    print(
        f"{'OVERALL':<12} {'':>3} {'':<10} {'':<6} "
        f"{overall['supported']:>10} {overall['unsupported']:>12} "
        f"{overall['abstention']:>11} {overall['other']:>6} {claims:>7} "
        f"{rate(overall['unsupported'], claims):>22}"
    )
    print(
        f"Overall: Supported {overall['supported']}, "
        f"Unsupported {overall['unsupported']}, "
        f"Abstention {overall['abstention']}, "
        f"Total claims {claims}, overall unsupported rate "
        f"{percent_rate(overall['unsupported'], claims)}."
    )


def summary_payload(
    groups: dict[tuple[str, int, str, str], Counter[str]],
    overall: Counter[str],
    keys: list[tuple[str, int, str, str]],
    sheet: Path,
) -> dict:
    cells = []
    for key in keys:
        counts = groups[key]
        size, k_value, retrieval, junk = key
        claims = total_of(counts)
        cells.append(
            {
                "chunk_size": size,
                "k": k_value,
                "retrieval": retrieval,
                "junk": junk,
                "supported": counts["supported"],
                "unsupported": counts["unsupported"],
                "abstention": counts["abstention"],
                "other": counts["other"],
                "claims": claims,
                "unsupported_claim_rate": rate(counts["unsupported"], claims),
            }
        )
    claims = total_of(overall)
    return {
        "source": "marking_sheet",
        "sheet": str(sheet),
        "note": (
            "Recomputed from the label column of this marking sheet. "
            "This is not the checked-in official summary."
        ),
        "cells": cells,
        "overall": {
            "supported": overall["supported"],
            "unsupported": overall["unsupported"],
            "abstention": overall["abstention"],
            "other": overall["other"],
            "claims": claims,
            "unsupported_claim_rate": rate(overall["unsupported"], claims),
            "overall_unsupported_rate": percent_rate(overall["unsupported"], claims),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute unsupported-claim rates from a marking sheet"
    )
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument(
        "--sheet",
        type=Path,
        default=None,
        help="Marking CSV (default: marking_sheet path in the official config)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional JSON path for the recomputed rates (will not overwrite published results)",
    )
    args = parser.parse_args()
    try:
        cfg = load_official_config(args.config)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    sheet = args.sheet if args.sheet is not None else repo_path(cfg["marking_sheet"])
    if not sheet.is_absolute():
        sheet = ROOT / sheet

    if not sheet.is_file():
        official = cfg["official_marking_sheet"]
        print(f"No marking sheet at {sheet}.", file=sys.stderr)
        print(
            f"Official sheet: python scripts/compute_unsupported_rates.py --sheet {official}\n"
            "A new run writes results/runs.jsonl (not checked in), then:\n"
            "python scripts/build_marking_sheet.py",
            file=sys.stderr,
        )
        print(_published_hint(cfg), file=sys.stderr)
        sys.exit(1)

    try:
        rows = load_rows(sheet)
    except (OSError, ValueError, csv.Error) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    groups, overall, skipped_k = aggregate(rows, cfg["blank_chunk_size_name"])
    if total_of(overall) == 0:
        print(f"No filled labels in {sheet}.", file=sys.stderr)
        print(
            "Fill column 'label' with supported, unsupported, or abstention.",
            file=sys.stderr,
        )
        print(_published_hint(cfg), file=sys.stderr)
        sys.exit(1)
    if skipped_k:
        print(f"Skipped {skipped_k} labeled row(s) with a non-integer k.", file=sys.stderr)

    keys = ordered_keys(groups, cfg)
    print(f"Marking sheet: {sheet}")
    print(
        "Empty labels are skipped. A blank chunk_size is "
        f"{cfg['blank_chunk_size_name']!r}. "
        "unsupported_claim_rate = unsupported / claims, shown to 3 decimal places. "
        "The overall line states that rate as a percent to 2 decimal places."
    )
    print_table(groups, overall, keys)
    print(_published_hint(cfg))
    sys.stdout.flush()

    if args.out is not None:
        dest = args.out if args.out.is_absolute() else ROOT / args.out
        protected = set(PROTECTED_OUTPUTS)
        protected.add(repo_path(cfg["official_marking_sheet"]).resolve())
        protected.add(repo_path(cfg["marking_sheet"]).resolve())
        if dest.resolve() in protected:
            print(
                f"ERROR: refusing to overwrite published file {dest}",
                file=sys.stderr,
            )
            sys.exit(1)
        dest.parent.mkdir(parents=True, exist_ok=True)
        payload = summary_payload(groups, overall, keys, sheet)
        dest.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote recomputed rates → {dest}")


if __name__ == "__main__":
    main()
