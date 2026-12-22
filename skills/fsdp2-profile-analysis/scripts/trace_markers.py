#!/usr/bin/env python3
"""Read one rank's complete Chrome trace, keeping host and device evidence separate."""

import argparse
import gzip
import json
import sys
import zlib
from collections import defaultdict
from decimal import InvalidOperation
from pathlib import Path

from fsdp_profile import fsdp, kineto
from fsdp_profile.timeline import ns, official_partition
from fsdp_profile.trace_stream import Reader

TRACKS = {
    "Computing": "COMPUTE",
    "Communication": "COMMUNICATION",
    "Communication(Not Overlapped)": "COMM_NOT_OVERLAP_COMP",
    "Free": "FREE",
}


def read_trace(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as stream:
        yield from Reader(stream).events()


def interval(event):
    a, d = ns(event["ts"], 1000), ns(event["dur"], 1000)
    if d < 0:
        raise ValueError("Negative trace duration")
    return a, a + d


def trace_report(events, pid=None, step=None, overlap_pid=None, start_us=None, end_us=None,
                 step_prefix="ProfilerStep#"):
    pattern = kineto.step_pattern(step_prefix)
    if (start_us is None) != (end_us is None) or (step is not None and start_us is not None):
        raise ValueError("Use a single ProfilerStep or both absolute --start-us and --end-us")
    start, end = (ns(start_us, 1000), ns(end_us, 1000)) if start_us is not None else (None, None)
    hosts = defaultdict(list)
    steps = defaultdict(list)
    official_processes = set()
    official_threads = set()
    device_events = []
    collector = kineto.LaunchLinks()
    for index, e in enumerate(events):
        name = e.get("name", "")
        if e.get("ph") == "M" and e.get("args", {}).get("name") == "Overlap Analysis":
            if name == "process_name":
                official_processes.add(str(e["pid"]))
            elif name == "thread_name":
                official_threads.add((str(e["pid"]), str(e["tid"])))
        if e.get("ph") != "X" or not isinstance(name, str):
            continue
        collector.observe(index, e, interval)
        if overlap_pid is not None and str(e.get("pid")) == str(overlap_pid) and name in TRACKS:
            device_events.append((str(e.get("tid")), name, interval(e)))
        if e.get("cat") == "kernel" or not name.startswith(("FSDP::", step_prefix)):
            continue
        p = str(e["pid"])
        if pid is not None and p != str(pid):
            continue
        a, b = interval(e)
        match = pattern.fullmatch(name)
        if match:
            if int(match[1]) == step:
                steps[p].append((a, b))
        else:
            marker = fsdp.marker(a, b, e.get("tid"), name)
            if marker and b > a:
                hosts[p].append(marker)
    if len(hosts) > 1:
        raise ValueError("Multiple host processes, select --pid explicitly")
    host_pid = next(iter(hosts), str(pid) if pid is not None else None)
    if step is not None:
        candidates = (
            steps[host_pid] if host_pid else [v for values in steps.values() for v in values]
        )
        if len(candidates) != 1:
            raise ValueError(f"Need one matching {step_prefix} marker")
        start, end = candidates[0]
    markers = hosts.get(host_pid, [])
    tracks = defaultdict(list)
    if overlap_pid is not None:
        for tid, name, span in device_events:
            p = str(overlap_pid)
            if p in official_processes or (p, tid) in official_threads:
                tracks[TRACKS[name]].append(span)
        if not set(TRACKS.values()) <= tracks.keys():
            raise ValueError(
                "Missing Overlap Analysis metadata or one of four explicit tracks for --overlap-pid"
            )
    if not markers and not tracks:
        raise ValueError(
            "No supported complete FSDP2 markers. For official tracks select --overlap-pid"
        )
    if start is None:
        intervals = [r for rows in tracks.values() for r in rows] or [
            (m.start, m.end) for m in markers
        ]
        start, end = min(a for a, b in intervals), max(b for a, b in intervals)
    if end <= start:
        raise ValueError("Trace window must have positive length")
    summary = fsdp.host_summary(markers, start, end)
    if not summary and not tracks:
        raise ValueError("No supported FSDP2 markers in selected window")
    data = dict(
        schema_version=1,
        source_kind="chrome_trace",
        pid=host_pid,
        step=step,
        overlap_pid=overlap_pid,
        window=dict(
            origin_ns=start, start_s=0, end_s=(end - start) / 1e9, duration_s=(end - start) / 1e9
        ),
        step_prefix=step_prefix,
        fsdp2=dict(host_markers=summary),
    )
    if collector.kernels:
        data["fsdp2"]["kineto_links"] = collector.report(host_pid, markers, start, end)
    links = data["fsdp2"].get("kineto_links", {})
    data["fsdp2"]["evidence"] = fsdp.evidence(summary, links.get("window_candidates", 0),
                                               len(links.get("linked", [])))
    if tracks:
        metrics, _ = official_partition(tracks, start, end)
        metrics["source"] = "trace:Overlap Analysis"
        data["metrics"] = metrics
    return data


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("trace", type=Path)
    p.add_argument("--step-prefix", default="ProfilerStep#", help="Host step marker prefix before an integer")
    p.add_argument("--pid", help="Host process ID, not a rank")
    p.add_argument("--step", type=int, help="Exact ProfilerStep#N host interval")
    p.add_argument("--start-us", help="Absolute Chrome timestamp, microseconds")
    p.add_argument("--end-us")
    p.add_argument(
        "--overlap-pid", help="Opt in to explicit Ascend Overlap Analysis tracks for one PID"
    )
    args = vars(p.parse_args())
    try:
        data = trace_report(read_trace(args.pop("trace")), **args)
        print(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        OverflowError,
        AttributeError,
        InvalidOperation,
        EOFError,
        zlib.error,
        RecursionError,
    ) as exc:
        print(f"Trace stopped: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
