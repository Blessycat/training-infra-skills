#!/usr/bin/env python3
"""Analyze Ascend exports or a PyTorch Chrome Trace without importing the training project."""

import argparse
import csv
import json
import sqlite3
import sys
import zlib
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
    parser.add_argument("directory", type=Path, help="Ascend 采集目录或单个 Chrome Trace 文件")
    parser.add_argument("--json", action="store_true", help="默认输出 JSON")
    group = parser.add_argument_group("Chrome Trace")
    group.add_argument("--step-prefix", help="训练步标记的字面前缀，后接十进制步号")
    group.add_argument("--pid", help="主机进程 ID")
    group.add_argument("--start-us", help="窗口起点，绝对微秒")
    group.add_argument("--end-us", help="窗口终点，绝对微秒")
    group.add_argument("--overlap-pid", help="核实过的 Ascend Overlap Analysis 进程号")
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
        if (args.directory.is_dir() and not args.cluster and args.scope == "capture" and
                all(value is None for value in (args.start, args.end, args.rank, args.step, args.origin_ns,
                                                  args.group_map, args.layer_map, args.rank_timing))):
            args.inspect = True
        trace_options = any(x is not None for x in (args.pid, args.start_us, args.end_us, args.overlap_pid))
        if args.step_prefix is not None and (not args.directory.is_file() or not args.step_prefix.strip()
                                            or not args.inspect and args.step is None):
            raise ValueError("--step-prefix 需要 Trace 文件及 --step 或 --inspect")
        if args.directory.is_file():
            import trace_markers
            from fsdp_profile.kineto import inventory as trace_inventory
            if args.cluster or args.scope != "capture" or any(x is not None for x in (
                    args.rank, args.start, args.end, args.origin_ns, args.group_map, args.layer_map, args.rank_timing)):
                raise ValueError("单份 Trace 使用 --pid 和 --step 或微秒窗口，不能混用 Ascend 目录参数")
            source = trace_markers.read_trace(args.directory)
            if args.inspect:
                if trace_options or args.step is not None:
                    raise ValueError("--inspect 仅用于查看采集内容")
                report = trace_inventory(source, args.step_prefix or "ProfilerStep#")
            else:
                report = trace_markers.trace_report(source, pid=args.pid, step=args.step, overlap_pid=args.overlap_pid,
                                                    start_us=args.start_us, end_us=args.end_us,
                                                    step_prefix=args.step_prefix or "ProfilerStep#")
            print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))
            return 0
        if trace_options:
            raise ValueError("Trace 选项需要指定单份原始 Trace 文件")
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
        EOFError,
        RecursionError,
        zlib.error,
    ) as exc:
        print(f"Analysis stopped: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
