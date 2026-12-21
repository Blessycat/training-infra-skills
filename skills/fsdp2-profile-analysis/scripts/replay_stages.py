#!/usr/bin/env python3
"""Read previously segmented cycles and exclusive communication partitions, never raw events."""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

from fsdp_profile import windows as diag


def seconds(value):
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("Invalid time in archive")
    return value


def check(a, b):
    if abs(a - b) > 1e-7:
        raise ValueError(f"Inconsistent archive timestamps or totals: {a} vs {b}")


def buckets(partition):
    result = []
    for name, value in partition.items():
        members = []
        if name != "UNASSIGNED":
            for pair in name.split(" & "):
                group, op = pair.split("/", 1)
                members.append(dict(group=group, op=op))
        result.append(dict(seconds=seconds(value), members=members))
    return sorted(result, key=lambda v: -v["seconds"])


def replay(stages, comm):
    rows, totals = [], Counter()
    if not stages or len(stages) != len(comm["cycles"]):
        raise ValueError("Missing archived cycles")
    for i, (x, y) in enumerate(zip(stages, comm["cycles"]), 1):
        if i != x["index"] or i != y["index"]:
            raise ValueError("Mismatched cycle numbers")
        a, b, c = (seconds(x[k]) for k in ("start_s", "backward_start_s", "end_s"))
        if not a < b < c:
            raise ValueError("Invalid cycle boundaries")
        check(a, rows[-1]["end_s"] if rows else 0)
        check(c - a, seconds(x["duration_s"]))
        row = dict(
            index=i,
            start_s=a,
            backward_start_s=b,
            end_s=c,
            duration_s=c - a,
            buckets=buckets(y["partition"]),
        )
        for phase, duration in (("forward", b - a), ("backward", c - b)):
            row[phase] = {
                k: seconds(x[phase + "_metrics"][track]) for k, track in zip(diag.KEYS, diag.TRACKS)
            }
            if sum(row[phase].values()) > duration + 1e-7:
                raise ValueError("Phase tracks exceed wall time")
        for key in diag.KEYS:
            row[key] = row["forward"][key] + row["backward"][key]
        check(sum(v["seconds"] for v in row["buckets"]), row["uncovered_communication"])
        totals.update({k: seconds(v) for k, v in y["partition"].items()})
        rows.append(row)
    check(rows[-1]["end_s"], seconds(comm["window_end_s"]))
    total = sum(totals.values())
    check(total, seconds(comm["official_uncovered_s"]))
    for name in set(totals) | set(comm["partition"]):
        check(totals[name], seconds(comm["partition"].get(name, 0)))
    parts = buckets(totals)
    return dict(
        schema_version=1,
        source_kind="segmented_archive",
        micro_steps=rows,
        micro_summary=diag.cycle_summary(rows),
        attribution=dict(
            total_s=total,
            buckets=parts,
            unassigned_s=totals["UNASSIGNED"],
            concurrent_s=sum(p["seconds"] for p in parts if len(p["members"]) > 1),
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stages", type=Path, help="JSONL with one cycles record")
    parser.add_argument("communication", type=Path, help="Matching exclusive partition JSON")
    args = parser.parse_args()
    try:
        with args.stages.open(encoding="utf-8") as f:
            items = [json.loads(line) for line in f if line.strip()]
        candidates = [x["cycles"] for x in items if isinstance(x, dict) and "cycles" in x]
        if len(candidates) != 1:
            raise ValueError("Expected exactly one cycle list")
        report = replay(candidates[0], json.loads(args.communication.read_text(encoding="utf-8")))
        print(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2))
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        print(f"Replay stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
