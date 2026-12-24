#!/usr/bin/env python3
"""Read Ascend profiler exports without importing torch or executing workloads."""

import argparse
import csv
import json
import sqlite3
import sys
from decimal import Decimal as Decimal
from decimal import InvalidOperation
from pathlib import Path

# Also support tests and callers loading this script via importlib.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
from fsdp_profile.ascend import COMM_NAME as COMM_NAME
from fsdp_profile.ascend import (
    exports,
    inventory,
    load_json,
    rank_of,
    validate_group_map,
)
from fsdp_profile.ascend import unique_object as unique_object
from fsdp_profile.pipeline import analyze, rank_summary
from fsdp_profile.timeline import ns as ns
from fsdp_profile.timeline import official_partition as official_partition
from fsdp_profile.timeline import partition as partition
from fsdp_profile.timeline import status as status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--inspect",
        action="store_true",
        help="List exports, available tables and step ranges; do not calculate ratios.",
    )
    parser.add_argument("--rank", type=int)
    parser.add_argument(
        "--start", help="Seconds from earliest STEP_TIME start, or explicit origin."
    )
    parser.add_argument("--end", help="Exclusive end in seconds from same origin.")
    parser.add_argument("--origin-ns", type=int)
    parser.add_argument(
        "--scope",
        choices=["micro-step", "optimizer-step", "training-window", "capture"],
        default="capture",
    )
    parser.add_argument("--window-note", default="未附日志边界说明")
    parser.add_argument(
        "--group-map",
        type=Path,
        help="JSON {group: {label, evidence}}; omit to leave groups unclassified.",
    )
    parser.add_argument(
        "--layer-map", type=Path, help="Optional verified event-to-module evidence JSON."
    )
    parser.add_argument(
        "--cluster",
        action="store_true",
        help="Compare the same full profiler step across rank exports or a timing CSV.",
    )
    parser.add_argument("--rank-timing", type=Path, help="Optional rank_timing.csv for --cluster")
    parser.add_argument("--step", type=int, help="Full profiler Step ID, required for --cluster")
    args = parser.parse_args()
    try:
        if args.inspect and (
            args.cluster
            or args.scope != "capture"
            or any(
                x is not None
                for x in (
                    args.rank,
                    args.step,
                    args.rank_timing,
                    args.start,
                    args.end,
                    args.group_map,
                    args.layer_map,
                    args.origin_ns,
                )
            )
        ):
            raise ValueError("--inspect is an inventory operation, use it alone")
        if args.cluster:
            if (
                args.step is None
                or args.inspect
                or any(
                    v is not None
                    for v in (
                        args.start,
                        args.end,
                        args.rank,
                        args.origin_ns,
                        args.group_map,
                        args.layer_map,
                    )
                )
                or args.scope != "capture"
            ):
                raise ValueError(
                    "--cluster needs --step and compares whole steps only, without single-rank options"
                )
            report = {
                "schema_version": 1,
                "rank_comparison": rank_summary(args.directory, args.rank_timing, args.step),
            }
        elif args.rank_timing is not None:
            raise ValueError("--rank-timing requires --cluster")
        elif args.inspect:
            report = inventory(args.directory)
        else:
            if args.step is not None and (args.start is not None or args.end is not None):
                raise ValueError("Use either --step or --start and --end")
            if args.step is None and (args.start is None or args.end is None):
                raise ValueError("Use --inspect first, then select --step or --start and --end.")
            found = exports(args.directory)
            if args.rank is not None:
                found = [p for p in found if rank_of(p) == args.rank]
            if len(found) != 1:
                raise ValueError(
                    f"Need one export; found {len(found)}. Select --rank or an exact ASCEND_PROFILER_OUTPUT directory."
                )
            if args.group_map and not args.group_map.is_file():
                raise ValueError(f"Group map does not exist: {args.group_map}")
            if args.layer_map and not args.layer_map.is_file():
                raise ValueError("Missing layer-map file")
            layer_map = load_json(args.layer_map) if args.layer_map else None
            if args.layer_map and layer_map is None:
                raise ValueError("Invalid layer-map")
            group_map = load_json(args.group_map) if args.group_map else {}
            validate_group_map(group_map)
            report = analyze(
                found[0],
                args.start,
                args.end,
                args.scope,
                args.window_note,
                group_map,
                args.origin_ns,
                layer_map,
                args.step,
            )
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    except (
        ValueError,
        OSError,
        sqlite3.Error,
        InvalidOperation,
        KeyError,
        TypeError,
        AttributeError,
        OverflowError,
        csv.Error,
    ) as exc:
        print(f"Analysis stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
