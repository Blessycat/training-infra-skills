"""Read Ascend exports in a read-only transaction and normalize IDs and timestamps."""

import collections
import csv
import json
import re
import sqlite3
from bisect import bisect_right
from decimal import InvalidOperation

from . import fsdp
from .ascend_links import columns
from .timeline import length, merge, ns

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
    db.execute("PRAGMA temp_store=MEMORY")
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
                    "has_framework_connections": {
                        "PYTORCH_API",
                        "CONNECTION_IDS",
                        "COMMUNICATION_OP",
                    }
                    <= tables,
                    "has_memory_counters": "NPU_OP_MEM" in tables or (folder / "memory_record.csv").is_file(),
                    "has_device_tasks": {"TASK", "COMPUTE_TASK_INFO"} <= tables,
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
        thread = "globalTid" if "globalTid" in columns(db, "PYTORCH_API") else "NULL"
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
    if {"startNs", "endNs", "name"} <= columns(db, "CANN_API"):
        for a, b, n in db.execute(
            "SELECT startNs,endNs,name FROM CANN_API WHERE CAST(startNs AS INTEGER)<? AND CAST(endNs AS INTEGER)>?",
            (end, start),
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
