#!/usr/bin/env python3
"""Read Ascend profiler exports without importing torch or executing workloads."""

import argparse
import collections
import csv
import json
import re
import sqlite3
import sys
from bisect import bisect_right
from decimal import Decimal, DecimalException, InvalidOperation
from pathlib import Path

# Also support tests and callers loading this script via importlib.
if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
import diagnostics as diag
import fsdp
import triage

COMM_NAME = re.compile(
    r"(?:hcom_|hccl|(?:^|[_:])(?:all_?gather|all_?reduce|all_?to_?allv?|reduce_?scatter|broadcast|send|recv)(?:aicpu|kernel|[_:]|$))",
    re.I,
)


def official_intervals(db):
    """Read profiler's analyzed tracks; scheduler lifetimes are not HCCL intervals."""
    if not table_exists(db, "OVERLAP_ANALYSIS") or not table_exists(
        db, "ENUM_OVERLAP_ANALYSIS_TYPE"
    ):
        raise ValueError(
            "Official OVERLAP_ANALYSIS tracks are required for exact subwindow ratios. Kernel-name heuristics are not a substitute; use the original full-window summary or export the analysis database."
        )
    types = dict(db.execute("SELECT id,name FROM ENUM_OVERLAP_ANALYSIS_TYPE"))
    result = collections.defaultdict(list)
    devices = set()
    for device, a, b, kind in db.execute(
        "SELECT deviceId,startNs,endNs,type FROM OVERLAP_ANALYSIS"
    ):
        devices.add(device)
        a, b = int(a), int(b)
        if b < a:
            raise ValueError("Negative OVERLAP_ANALYSIS duration.")
        if kind not in types:
            raise ValueError("Unknown overlap enum ID")
        result[types[kind]].append((a, b))
    if len(devices) != 1:
        raise ValueError("OVERLAP_ANALYSIS must contain exactly one device.")
    for name in ("COMPUTE", "COMMUNICATION", "COMM_NOT_OVERLAP_COMP", "FREE"):
        if name not in types.values():
            raise ValueError(f"Missing official overlap enum: {name}")
    return result


def official_partition(tracks, start, end):
    selected = {
        k: merge(clipped(tracks.get(k, []), start, end))
        for k in ("COMPUTE", "COMMUNICATION", "COMM_NOT_OVERLAP_COMP", "FREE")
    }
    c, m, nc, f = (length(selected[k]) for k in selected)
    total = c + nc + f
    coverage = merge(selected["COMPUTE"] + selected["COMM_NOT_OVERLAP_COMP"] + selected["FREE"])
    if not total or length(coverage) != total or len(coverage) != 1:
        raise ValueError(
            "Official three-track coverage is empty, overlapping, or contains an internal gap."
        )
    # Equal durations do not imply equal sets of timestamps.
    if merge(selected["COMPUTE"] + selected["COMMUNICATION"]) != merge(
        selected["COMPUTE"] + selected["COMM_NOT_OVERLAP_COMP"]
    ):
        raise ValueError(
            "Official communication-only track disagrees with compute/communication intervals."
        )
    values = {"compute": c, "uncovered_communication": nc, "free": f}
    metrics = {
        k: {"seconds": v / 1e9, "percent": v * 100 / total, "status": status(k, v * 100 / total)}
        for k, v in values.items()
    }
    metrics.update(
        overlap_seconds=(m - nc) / 1e9,
        compute_only_seconds=(c - m + nc) / 1e9,
        communication_union_seconds=m / 1e9,
        denominator_seconds=total / 1e9,
        leading_unclassified_seconds=(coverage[0][0] - start) / 1e9,
        trailing_unclassified_seconds=(end - coverage[-1][1]) / 1e9,
        source="OVERLAP_ANALYSIS",
    )
    return metrics, selected["FREE"]


def ns(value, multiplier=1):
    try:
        n = Decimal(str(value).strip()) * multiplier
    except DecimalException as exc:
        raise ValueError("Invalid timestamp or duration") from exc
    if not n.is_finite() or abs(n) > 2**63 - 1:
        raise ValueError("Invalid timestamp or duration")
    return int(n)


def merge(intervals):
    result = []
    for a, b in sorted(intervals):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(b, result[-1][1])
        else:
            result.append([a, b])
    return result


def length(intervals):
    return sum(b - a for a, b in merge(intervals))


def clipped(intervals, start, end):
    return [(max(a, start), min(b, end)) for a, b in intervals if a < end and b > start]


def status(kind, percent):
    if kind == "compute":
        return "no_reference"
    if kind == "free":
        return "good" if percent < 3 else "attention"
    return "good" if percent < 10 else ("attention" if percent > 20 else "observe")


def partition(compute, communication, start, end):
    """Synthetic interval oracle for tests only. Real exports require official_partition."""
    if end <= start:
        raise ValueError("Window end must be greater than start.")
    compute = merge(clipped(compute, start, end))
    communication = merge(clipped(communication, start, end))
    c, m = length(compute), length(communication)
    busy = merge(compute + communication)
    total, active = end - start, length(busy)
    overlap = c + m - active
    values = {"compute": c, "uncovered_communication": active - c, "free": total - active}
    metrics = {
        k: {"seconds": v / 1e9, "percent": v * 100 / total, "status": status(k, v * 100 / total)}
        for k, v in values.items()
    }
    metrics.update(
        overlap_seconds=overlap / 1e9,
        compute_only_seconds=(c - overlap) / 1e9,
        communication_union_seconds=m / 1e9,
    )
    gaps, prev = [], start
    for a, b in busy:
        if a > prev:
            gaps.append((prev, a))
        prev = b
    if prev < end:
        gaps.append((prev, end))
    assert sum(values.values()) == total
    return metrics, gaps


def exports(root):
    if not root.is_dir():
        raise ValueError(f"Not a directory: {root}")
    found = set()
    for name in ("kernel_details.csv", "step_trace_time.csv", "ascend_pytorch_profiler_*.db"):
        for path in root.rglob(name):
            if path.is_file() and (
                path.parent.name == "ASCEND_PROFILER_OUTPUT"
                or path.parent == root
                or name.endswith(".db")
            ):
                found.add(path.parent.resolve())
    return sorted(found)


def rank_of(folder):
    directory_rank = None
    for part in reversed(folder.parts):
        match = re.match(r"rank[_-]?(\d+)(?:\D|$)", part, re.I)
        if match:
            directory_rank = int(match[1])
            break
    dbs = list(folder.glob("ascend_pytorch_profiler_*.db"))
    if len(dbs) == 1:
        match = re.search(r"_(\d+)\.db$", dbs[0].name)
        if match:
            rank = int(match[1])
            if directory_rank is not None and directory_rank != rank:
                raise ValueError("Rank mismatch between directory and profiler database")
            return rank
    return directory_rank


def database(folder):
    dbs = list(folder.glob("ascend_pytorch_profiler_*.db"))
    if not dbs:
        return None
    if len(dbs) != 1:
        raise ValueError(f"Multiple profiler databases in {folder}; select a single export.")
    db = sqlite3.connect(dbs[0].resolve().as_uri() + "?mode=ro", uri=True)
    db.execute("PRAGMA query_only=ON")
    db.execute("PRAGMA trusted_schema=OFF")
    db.execute("BEGIN")
    return db


def table_exists(db, name):
    return (
        db is not None
        and db.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
        ).fetchone()
        is not None
    )


def bounds(db):
    if not table_exists(db, "STEP_TIME"):
        return []
    columns = {r[1] for r in db.execute("PRAGMA table_info(STEP_TIME)")}
    step_column = next((k for k in ("stepId", "step", "id") if k in columns), None)
    if step_column is None or not {"startNs", "endNs"} <= columns:
        raise ValueError(
            "Unsupported STEP_TIME schema; inspect columns before choosing a time origin."
        )
    steps = [
        dict(id=r[0], start_ns=int(r[1]), end_ns=int(r[2]))
        for r in db.execute(
            f'SELECT "{step_column}",startNs,endNs FROM STEP_TIME ORDER BY startNs+0'
        )
    ]
    if any(r["end_ns"] <= r["start_ns"] for r in steps):
        raise ValueError("Invalid STEP_TIME duration")
    if any(a["end_ns"] > b["start_ns"] for a, b in zip(steps, steps[1:])):
        raise ValueError("Ambiguous overlapping STEP_TIME ranges")
    return steps


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("Duplicate JSON key: " + k)
        result[k] = v
    return result


def load_json(path):
    return (
        json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique_object)
        if path.is_file()
        else {}
    )


def kernels(folder, expected_device=None):
    path = folder / "kernel_details.csv"
    if not path.exists():
        return []
    has_rows = False
    devices = set()
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"Name", "Start Time(us)", "Duration(us)"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError(f"Unsupported kernel_details.csv columns; required {sorted(required)}")
        for line, row in enumerate(reader, 2):
            device = row.get("Device_id", "").strip()
            if device:
                devices.add(device)
                if expected_device is not None and str(expected_device) != device:
                    raise ValueError("Kernel and overlap device IDs differ")
            if len(devices) > 1:
                raise ValueError(
                    "Multiple device IDs in one kernel CSV; select a single-device export before calculating ratios."
                )
            try:
                a, duration = ns(row["Start Time(us)"], 1000), ns(row["Duration(us)"], 1000)
            except (InvalidOperation, ValueError) as exc:
                raise ValueError(f"Invalid kernel timestamp at row {line}") from exc
            if duration < 0:
                raise ValueError(f"Negative kernel duration at row {line}")
            name = row["Name"]
            explicit = (
                "COMMUNICATION"
                in (row.get("Accelerator Core", "") + " " + row.get("Type", "")).upper()
            )
            kind = "communication" if explicit or COMM_NAME.search(name) else "compute"
            if kind == "communication" and "aicpu" in name.lower():
                kind = "communication_scheduler"
            has_rows = True
            yield a, a + duration, kind, name
    if not has_rows:
        raise ValueError("Kernel export is empty; do not interpret absent data as 100% Free.")


def summaries(folder):
    path = folder / "step_trace_time.csv"
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        if (
            not reader.fieldnames
            or "Step" not in reader.fieldnames
            or len(set(reader.fieldnames)) != len(reader.fieldnames)
        ):
            raise ValueError("Invalid or duplicated columns in step_trace_time.csv")
        rows = list(reader)
        if any(None in row or None in row.values() for row in rows):
            raise ValueError("Malformed row in step_trace_time.csv")
        return rows


def inventory(root):
    result = []
    for folder in exports(root):
        db = database(folder)
        try:
            steps = bounds(db)
            tables = (
                {
                    name
                    for (name,) in db.execute("SELECT name FROM sqlite_master WHERE type='table'")
                }
                if db
                else set()
            )
            result.append(
                {
                    "directory": str(folder),
                    "rank": rank_of(folder),
                    "steps": steps,
                    "summary_raw_us": summaries(folder),
                    "has_official_tracks": {"OVERLAP_ANALYSIS", "ENUM_OVERLAP_ANALYSIS_TYPE"}
                    <= tables,
                    "has_communication_ops": "COMMUNICATION_OP" in tables,
                    "has_host_markers": "PYTORCH_API" in tables,
                    "has_kernel_csv": (folder / "kernel_details.csv").is_file(),
                }
            )
        finally:
            if db:
                db.close()
    return {
        "exports": result,
        "note": "Profiler steps are callback boundaries, not necessarily optimizer updates. Inspect logs/schedule and choose a training-only window.",
    }


def event_stats(events):
    return {
        "count": len(events),
        "sum_s": sum(b - a for a, b in events) / 1e9,
        "union_s": length(events) / 1e9,
    }


def events(db, start, end, origin):
    warnings, host, phases = [], collections.defaultdict(list), []
    names = (
        dict(db.execute("SELECT id,value FROM STRING_IDS"))
        if table_exists(db, "STRING_IDS")
        else {}
    )
    rows, markers, fsdp_markers = [], [], []
    if table_exists(db, "PYTORCH_API"):
        thread = "globalTid" if "globalTid" in fsdp.columns(db, "PYTORCH_API") else "NULL"
        for a, b, n, tid in db.execute(f"SELECT startNs,endNs,name,{thread} FROM PYTORCH_API"):
            a, b = int(a), int(b)
            name = names.get(n, str(n))
            if name.startswith("FSDP::"):
                event = fsdp.marker(a, b, tid, name)
                if event:
                    fsdp_markers.append(event)
            if name.startswith("autograd::engine::evaluate_function:"):
                markers.append((a, b, "B"))
            elif name == "CheckpointFunction" or name.startswith("Forward#"):
                markers.append((a, b, "F"))
            elif name.startswith("Optimizer.step"):
                markers.append((a, b, "O"))
            if a < end and b > start:
                rows.append((a, b, name))
                category = (
                    "Enqueue@*"
                    if name.startswith("Enqueue@")
                    else "Dequeue@*"
                    if name.startswith("Dequeue@")
                    else name
                )
                if category in (
                    "Enqueue@*",
                    "Dequeue@*",
                    "aten::_local_scalar_dense",
                    "aten::nonzero",
                    "aten::item",
                ):
                    host[category].append((max(a, start), min(b, end)))
    else:
        warnings.append(
            "PYTORCH_API absent: forward/backward/optimizer and host events are unavailable, not zero."
        )

    def add_phase(name, a, b, evidence, confidence="marker-envelope"):
        lo, hi = max(a, start), min(b, end)
        if hi > lo:
            phases.append(
                {
                    "name": name,
                    "start_s": (lo - origin) / 1e9,
                    "end_s": (hi - origin) / 1e9,
                    "duration_s": (hi - lo) / 1e9,
                    "start_ns": lo,
                    "end_ns": hi,
                    "evidence": evidence,
                    "confidence": confidence,
                }
            )

    backward = [(a, b) for a, b, n in rows if n.startswith("autograd::engine::evaluate_function:")]
    optimizers = [(a, b, n) for a, b, n in rows if n.startswith("Optimizer.step")]
    forward = [(a, b) for a, b, n in rows if n == "CheckpointFunction" or n.startswith("Forward#")]
    if backward:
        first, last = min(a for a, b in backward), max(b for a, b in backward)
        backward_union = merge(backward)
        starts = [a for a, b in backward_union]

        def in_backward(t):
            index = bisect_right(starts, t) - 1
            return index >= 0 and t < backward_union[index][1]

        multiple_cycles = any(a > first and not in_backward(a) for a, b in forward)
        if multiple_cycles:
            warnings.append(
                "Multiple forward/backward cycles detected; see micro_steps for bounded marker pairs, not a single backward envelope."
            )
        if not multiple_cycles and forward and any(a < first for a, b in forward):
            add_phase(
                "前向候选区间",
                start,
                first,
                "Window start to first autograd evaluation; verify beginning is not mid-forward.",
                "candidate",
            )
        if not multiple_cycles:
            add_phase(
                "反向（含重计算）标记包络",
                first,
                last,
                "autograd::engine::evaluate_function:*; envelope is not active time.",
            )
        tail = min((a for a, b, n in optimizers if a >= last), default=end)
        if any(
            a >= last
            and any(k in n for k in ("norm", "_foreach_mul_", "root_post_backward", "scalar_dense"))
            for a, b, n in rows
        ):
            add_phase(
                "反向收尾/更新前处理候选",
                last,
                tail,
                "Post-backward, norm/scaling/synchronization markers; not post-optimizer processing.",
                "candidate",
            )
    for a, b, n in optimizers:
        add_phase("优化器核心调用", a, b, n, "explicit-marker")
    if table_exists(db, "CANN_API"):
        for a, b, n in db.execute(
            "SELECT startNs,endNs,name FROM CANN_API WHERE startNs<? AND endNs>?", (end, start)
        ):
            name = names.get(n, str(n))
            a, b = int(a), int(b)
            if "launch" in name.lower() or "synchron" in name.lower():
                host["CANN/" + name].append((max(a, start), min(b, end)))
    warnings.append(
        "Phase ranges are CPU-marker envelopes, not exclusive device attribution. Recompute stays in backward; missing optimizer/postprocessing markers mean unobserved."
    )
    return (
        phases,
        [{"name": n, **event_stats(v)} for n, v in sorted(host.items())],
        warnings,
        names,
        markers,
        fsdp_markers,
    )


def validate_group_map(mapping):
    if not isinstance(mapping, dict):
        raise ValueError("group-map must be a JSON object: {group: {label, evidence}}.")
    for group, entry in mapping.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{group}: group-map entry must be an object with label and evidence.")
        if any(
            not isinstance(entry.get(key), str) or not entry[key].strip()
            for key in ("label", "evidence")
        ):
            raise ValueError(
                f"{group}: group-map requires nonempty text label and evidence; rank count alone is not proof."
            )


def comm_groups(ops, folder, start, end, mapping):
    metadata = load_json(folder.parent / "profiler_metadata.json").get("parallel_group_info", {})
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for op in ops:
        groups[op.group][op.name.split("__")[0]].append((max(op.start, start), min(op.end, end)))
    result = []
    for group, ops in sorted(groups.items()):
        entry = mapping.get(group, {})
        if entry and (not entry.get("label") or not entry.get("evidence")):
            raise ValueError(
                f"{group}: group-map requires label and evidence; rank count alone is not proof."
            )
        result.append(
            {
                "group": group,
                "label": entry.get("label", "未确认用途"),
                "mapping_evidence": entry.get("evidence", "需结合组成员与建组/调用代码确认"),
                "ranks": metadata.get(group, {}).get("global_ranks", []),
                "operations": [{"name": n, **event_stats(v)} for n, v in sorted(ops.items())],
            }
        )
    return result


def analyze(
    folder, begin, finish, scope, note, group_map=None, origin_ns=None, layer_map=None, step=None
):
    group_map = {} if group_map is None else group_map
    validate_group_map(group_map)
    db = database(folder)
    try:
        steps = bounds(db)
        warnings = []
        if not (folder / "kernel_details.csv").is_file():
            warnings.append("No kernel_details.csv. Kernel hotspots unavailable.")
        if origin_ns is not None:
            origin, origin_source = origin_ns, "explicit --origin-ns"
        elif steps:
            origin, origin_source = min(s["start_ns"] for s in steps), "earliest STEP_TIME.startNs"
        else:
            raise ValueError(
                "No STEP_TIME origin. Supply --origin-ns from trace metadata; do not silently use first kernel (would omit leading Free)."
            )
        if step is not None:
            matches = [r for r in steps if str(r["id"]) == str(step)]
            if len(matches) != 1:
                raise ValueError("Expected exactly one matching STEP_TIME row")
            start, end = matches[0]["start_ns"], matches[0]["end_ns"]
            begin, finish = (start - origin) / diag.NS, (end - origin) / diag.NS
        else:
            start, end = origin + ns(begin, diag.NS), origin + ns(finish, diag.NS)
        if end <= start:
            raise ValueError("end must exceed start")
        if steps:
            covered = length(clipped([(s["start_ns"], s["end_ns"]) for s in steps], start, end))
            if covered != end - start:
                raise ValueError(
                    "Selected window crosses unrecorded STEP_TIME ranges; refusing to count missing capture as Free."
                )
        else:
            warnings.append(
                "No STEP_TIME coverage validation; user must confirm full capture coverage of requested window."
            )
        tracks = official_intervals(db)
        metrics, gaps = official_partition(tracks, start, end)
        phases, host, messages, names, markers, fsdp_markers = events(db, start, end, origin)
        device = db.execute("SELECT deviceId FROM OVERLAP_ANALYSIS LIMIT 1").fetchone()[0]
        ops = fsdp.operations(db, names, start, end, device)
        detail, cycles = diag.diagnose(
            db, tracks, markers, steps, origin, start, end, ops, group_map
        )
        detail["fsdp2"] = fsdp.analyze(
            db, fsdp_markers, ops, tracks, start, end, origin, rank_of(folder), layer_map, cycles
        )
        for row, parts in zip(detail["micro_steps"], detail["fsdp2"]["micro_exposure"]):
            if (
                abs(
                    sum(v for k, v in parts.items() if k.endswith("_ns"))
                    - row["uncovered_communication"] * diag.NS
                )
                > 0.5
            ):
                raise ValueError("FSDP micro-step exposure mismatch")
        if sum(detail["fsdp2"]["exposure"].values()) != length(
            clipped(tracks.get("COMM_NOT_OVERLAP_COMP", []), start, end)
        ):
            raise ValueError("FSDP event exposure does not conserve uncovered time")
        detail["validation"] = diag.crosscheck(
            steps, start, end, tracks, summaries(folder), official_partition, device
        )
        if detail["validation"]["status"] == "mismatch":
            raise ValueError(
                "Official CSV and DB disagree for the full step: "
                + str(detail["validation"]["mismatches"])
            )
        if (
            abs(detail["attribution"]["total_s"] - metrics["uncovered_communication"]["seconds"])
            > 1e-8
        ):
            raise ValueError("Uncovered communication time mismatch")
        if not detail["micro_steps"]:
            warnings.append(
                "No bounded marker pairs in selected window; partial cycles are excluded."
            )
        for phase in phases:
            lo, hi = phase["start_ns"], phase["end_ns"]
            if any(
                clipped(tracks.get(k, []), lo, hi)
                for k in ("COMPUTE", "COMM_NOT_OVERLAP_COMP", "FREE")
            ):
                phase["metrics"], _ = official_partition(tracks, lo, hi)
            else:
                phase["metrics"] = None
        warnings += messages
        warnings += [
            "Compute means non-communication device tasks, including AiCPU/data movement and overlapping communication; it is not MFU or AI Core utilization.",
            "Metrics use official OVERLAP_ANALYSIS tracks. Communication scheduler kernel lifetimes are not merged into communication. Preparing is excluded from the three-track denominator.",
            "Window selection and exclusion of checkpoint/init/export must be confirmed with logs; script does not automatically detect training completion.",
            "A micro-step, profiler step and optimizer update are different. No automatic extrapolation to the whole training step.",
        ]
        if scope == "capture":
            warnings.append(
                "Scope is raw capture, not verified training. Threshold badges describe only this capture window."
            )
        top = collections.defaultdict(list)
        for a, b, k, name in kernels(folder, device):
            if a < end and b > start:
                top[(k, name)].append((max(a, start), min(b, end)))
        report = {
            **detail,
            "schema_version": 1,
            "rank": rank_of(folder),
            "source_kind": "ascend_db",
            "window": {
                "step": step,
                "start_ns": start,
                "end_ns": end,
                "start_s": float(begin),
                "end_s": float(finish),
                "duration_s": (end - start) / 1e9,
                "scope": scope,
                "note": note,
                "origin_ns": origin,
                "origin_source": origin_source,
            },
            "metrics": metrics,
            "phases": phases,
            "host_events": host,
            "communication_groups": comm_groups(ops, folder, start, end, group_map or {}),
            "free_intervals": [
                {
                    "start_s": (a - origin) / 1e9,
                    "end_s": (b - origin) / 1e9,
                    "duration_s": (b - a) / 1e9,
                }
                for a, b in sorted(gaps, key=lambda x: x[1] - x[0], reverse=True)[:20]
            ],
            "top_device_tasks": [
                {"category": k, "name": n, **event_stats(v)}
                for (k, n), v in sorted(top.items(), key=lambda x: -length(x[1]))[:30]
            ],
            "warnings": warnings,
        }
        report["checks"] = triage.checks(report)
        return report
    finally:
        if db:
            db.close()


def rank_summary(root, timing, step):
    if timing:
        records = list(diag.read_timing(timing))
    else:
        records = []
        seen = set()
        for folder in exports(root):
            rank, lines = rank_of(folder), summaries(folder)
            if rank is None or not lines:
                raise ValueError("Each rank needs a rank ID and step_trace_time.csv")
            if rank in seen:
                raise ValueError("Multiple exports for the same Rank. Select one run.")
            seen.add(rank)
            selected = [line for line in lines if line["Step"].strip() == str(step)]
            if len(selected) != 1:
                raise ValueError(f"Expected exactly one row for Rank {rank}, Step {step}")
            records.append(diag.timing_row(rank, selected[0]))
    return diag.compare_ranks(records, step)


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
