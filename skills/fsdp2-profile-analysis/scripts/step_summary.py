#!/usr/bin/env python3
"""Summarize whole recorded steps or compare the same rank and step IDs in two exports."""

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from statistics import median

from fsdp_profile.ascend import exports, rank_of, summaries
from fsdp_profile.timeline import KEYS
from fsdp_profile.timing import timing_row

FIELDS = ("duration_s", *KEYS, "bubble_s")


def select(root, rank, steps):
    folders = [
        p for p in exports(root) if rank_of(p) == rank and (p / "step_trace_time.csv").is_file()
    ]
    if len(folders) != 1:
        raise ValueError(f"Expected exactly one export for rank {rank}, got {len(folders)}")
    result = {}
    devices = set()
    for raw in summaries(folders[0]):
        key = raw["Step"].strip()
        if key not in steps:
            continue
        if key in result:
            raise ValueError(f"Duplicate step {key} or multiple devices")
        devices.add(raw.get("Device_id", "").strip())
        row = timing_row(rank, raw)
        total = sum(row[k] for k in KEYS)
        if (
            total <= 0
            or row["duration_s"] <= 0
            or abs(total - row["duration_s"] - (row["bubble_s"] or 0)) > 3e-6
        ):
            raise ValueError(f"Inconsistent Stage + Bubble vs three tracks for step {key}")
        row["step"] = key
        row["three_tracks_s"] = total
        row["uncovered_pct"] = 100 * row["uncovered_communication"] / total
        result[key] = row
    if len(devices) > 1:
        raise ValueError("Multiple device IDs in step selection")
    missing = set(steps) - result.keys()
    if missing:
        raise ValueError(f"Missing step IDs: {sorted(missing)}")
    return [result[k] for k in steps]


def describe(rows):
    metrics = {}
    for field in (*FIELDS, "uncovered_pct"):
        if any(r[field] is None for r in rows):
            continue
        v = sorted(r[field] for r in rows)
        m = median(v)
        metrics[field] = dict(
            median=m,
            mad=median(abs(x - m) for x in v),
            p95=v[math.ceil(len(v) * 0.95) - 1],
            minimum=v[0],
            maximum=v[-1],
        )
    return dict(rows=rows, stats=metrics)


def summarize(root, rank, steps, candidate=None):
    ids = [str(i) for i in steps]
    if not ids or len(ids) != len(set(ids)) or rank < 0:
        raise ValueError("Choose a nonnegative rank and distinct steps")
    baseline = select(root, rank, ids)
    report = dict(
        schema_version=1,
        source_kind="step_summary",
        rank=rank,
        steps=ids,
        baseline=describe(baseline),
    )
    if candidate is not None:
        other = select(candidate, rank, ids)
        report["candidate"] = describe(other)
        # Paired differences. Never substitute the difference of marginal medians.
        report["paired_median_delta"] = {
            field: median(y[field] - x[field] for x, y in zip(baseline, other))
            for field in (*FIELDS, "uncovered_pct")
            if field in report["baseline"]["stats"] and field in report["candidate"]["stats"]
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--rank", type=int, required=True)
    parser.add_argument(
        "--steps", nargs="+", type=int, required=True, help="Explicit steady-state step IDs"
    )
    parser.add_argument(
        "--candidate",
        type=Path,
        help="Optional second export with matching workload, rank and steps",
    )
    args = parser.parse_args()
    try:
        result = summarize(args.directory, args.rank, args.steps, args.candidate)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        csv.Error,
    ) as exc:
        print(f"Summary stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
