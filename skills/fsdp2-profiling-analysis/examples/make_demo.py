#!/usr/bin/env python3
"""Create fictional, non-training data in a new directory, never overwrite files."""

import argparse
import csv
import gzip
import json
import sqlite3
import sys
import tempfile
from pathlib import Path

MS = 1_000_000
ORIGIN = 1_000_000_000
COLUMNS = (
    "Device_id",
    "Step",
    "Computing",
    "Communication(Not Overlapped)",
    "Overlapped",
    "Communication",
    "Free",
    "Stage",
    "Bubble",
    "Preparing",
)


def fixture(path):
    db = sqlite3.connect(path)
    db.executescript("""
    CREATE TABLE STEP_TIME(stepId INTEGER,startNs INTEGER,endNs INTEGER);
    CREATE TABLE ENUM_OVERLAP_ANALYSIS_TYPE(id INTEGER,name TEXT);
    CREATE TABLE OVERLAP_ANALYSIS(deviceId INTEGER,startNs INTEGER,endNs INTEGER,type INTEGER);
    CREATE TABLE STRING_IDS(id INTEGER,value TEXT);
    CREATE TABLE PYTORCH_API(startNs INTEGER,endNs INTEGER,globalTid INTEGER,name INTEGER,connectionId INTEGER);
    CREATE TABLE CONNECTION_IDS(id INTEGER,connectionId INTEGER);
    CREATE TABLE TASK(startNs INTEGER,endNs INTEGER,deviceId INTEGER,connectionId INTEGER,globalTaskId INTEGER);
    CREATE TABLE COMPUTE_TASK_INFO(globalTaskId INTEGER,name INTEGER);
    CREATE TABLE COMMUNICATION_OP(startNs INTEGER,endNs INTEGER,groupName INTEGER,
                                  opName INTEGER,connectionId INTEGER,deviceId INTEGER);
    CREATE TABLE CANN_API(startNs INTEGER,endNs INTEGER,globalTid INTEGER,connectionId INTEGER,name INTEGER);
    """)
    db.executemany(
        "INSERT INTO ENUM_OVERLAP_ANALYSIS_TYPE VALUES(?,?)",
        enumerate(["COMPUTE", "COMMUNICATION", "COMM_NOT_OVERLAP_COMP", "FREE"], 11),
    )
    labels = {}
    trace = []

    def label(s):
        if s not in labels:
            labels[s] = len(labels) + 1
            db.execute("INSERT INTO STRING_IDS VALUES(?,?)", (labels[s], s))
        return labels[s]

    start = ORIGIN
    for step, free in ((7, 3), (8, 7), (9, 5)):

        def t(ms, start=start):
            return start + ms * MS

        db.execute("INSERT INTO STEP_TIME VALUES(?,?,?)", (step, start, t(97 + free)))
        tracks = [
            [(0, 18), (23, 46), (50, 73), (78, 90)],
            [(10, 23), (41, 50), (70, 78), (84, 97)],
            [(18, 23), (46, 50), (73, 78), (90, 97)],
            [(97, 97 + free)],
        ]
        for kind, ranges in enumerate(tracks, 11):
            for a, b in ranges:
                db.execute("INSERT INTO OVERLAP_ANALYSIS VALUES(0,?,?,?)", (t(a), t(b), kind))
        events = [
            (0, 97 + free, f"ProfilerStep#{step}"),
            (0, 25, "Forward#1"),
            (25, 40, "autograd::engine::evaluate_function: LinearBackward"),
            (28, 30, "CheckpointFunction"),
            (40, 68, "Forward#2"),
            (68, 93, "autograd::engine::evaluate_function: LinearBackward"),
            (93, 97, "Optimizer.step#AdamW"),
            (6, 10, "FSDP::forward_prefetch for layers.1"),
            (7, 10, "FSDP::all_gather (layers.1) [pg=2]"),
            (23, 24, "FSDP::all_gather_copy_out (layers.1) [pg=2]"),
            (40, 43, "FSDP::pre_forward (layers.2)"),
            (40, 42, "FSDP::all_gather (layers.2)"),
            (80, 84, "FSDP::post_backward_reduce (layers.1)"),
        ]
        for a, b, name in events:
            db.execute("INSERT INTO PYTORCH_API VALUES(?,?,5,?,NULL)", (t(a), t(b), label(name)))
            trace.append(
                dict(ph="X", pid=100, tid=5, name=name, ts=t(a) // 1000, dur=(b - a) * 1000)
            )
        # One observable copy-out. Its device start (24 ms) and the independent
        # demand boundary supplied by the fixture (20 ms) have different meanings.
        index, edge, task = step * 100, step * 100 + 2, step * 100 + 3
        db.execute(
            "INSERT INTO PYTORCH_API VALUES(?,?,5,?,?)",
            (t(23), t(24), label("aclnnInplaceCopy"), index),
        )
        db.execute("INSERT INTO CONNECTION_IDS VALUES(?,?)", (index, edge))
        db.execute("INSERT INTO TASK VALUES(?,?,0,?,?)", (t(24), t(25), edge, task))
        db.execute(
            "INSERT INTO COMPUTE_TASK_INFO VALUES(?,?)", (task, label("aclnnInplaceCopy_kernel"))
        )
        for a, b, group, op, cid in [
            (10, 23, "shard", "hcom_allGather__1", 1),
            (20, 22, "experts", "hcom_alltoall__2", 2),
            (41, 50, "shard", "hcom_allGather__3", 3),
            (70, 78, "shared", "hcom_reduceScatter__4", 4),
            (84, 96, "shard", "hcom_reduceScatter__5", 5),
        ]:
            db.execute(
                "INSERT INTO COMMUNICATION_OP VALUES(?,?,?,?,?,0)",
                (t(a), t(b), label(group), label(op), step * 10 + cid),
            )
        for a, cid in [(8, 1), (81, 5)]:
            db.execute(
                "INSERT INTO CANN_API VALUES(?,?,5,?,?)",
                (t(a), t(a + 1), step * 10 + cid, label("launch")),
            )
        start = t(97 + free)
    db.commit()
    db.close()
    return trace


def build(root):
    root.mkdir(parents=True, exist_ok=False)
    for run, rank, free in (("A", 0, [3, 7, 5]), ("A", 1, [11, 7, 5]), ("B", 0, [2, 3, 3])):
        folder = root / run / f"rank_{rank}" / "ASCEND_PROFILER_OUTPUT"
        folder.mkdir(parents=True)
        with (folder / "step_trace_time.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for step, ms in enumerate(free, 7):
                w.writerow(
                    [rank, step, 76000, 21000, 22000, 43000, ms * 1000, (97 + ms) * 1000, 0, 0]
                )
        if (run, rank) == ("A", 0):
            trace = fixture(folder / "ascend_pytorch_profiler_0.db")
            with gzip.open(root / "host.json.gz", "wt", encoding="utf-8") as f:
                json.dump({"traceEvents": trace}, f)
    groups = {
        "shard": {"label": "FSDP", "evidence": "Synthetic shard-only group in this fixture"},
        "experts": {"label": "EP", "evidence": "Synthetic token-dispatch group in this fixture"},
    }
    layers = dict(rank=0, origin_ns=ORIGIN, events=[])
    for a, b, op, module, phase, extra in [
        (10, 23, "hcom_allGather__1", "layers.1", "forward", dict(need_ns=ORIGIN + 20 * MS)),
        (41, 50, "hcom_allGather__3", "layers.2", "forward", {}),
        (
            84,
            96,
            "hcom_reduceScatter__5",
            "layers.1",
            "backward",
            dict(backward_compute_end_ns=ORIGIN + 90 * MS),
        ),
    ]:
        layers["events"].append(
            dict(
                start_ns=ORIGIN + a * MS,
                end_ns=ORIGIN + b * MS,
                group="shard",
                op=op,
                module=module,
                phase=phase,
                evidence="Synthetic device dependency",
                **extra,
            )
        )
    for filename, data in (("groups.json", groups), ("layers-step7.json", layers)):
        (root / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def demo_report(root):
    """Run the same analysis and renderer that handle a user's own export."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from fsdp_profile.ascend import load_json
    from fsdp_profile.pipeline import analyze
    from render_report import document

    report = analyze(
        root / "A/rank_0/ASCEND_PROFILER_OUTPUT",
        None,
        None,
        "capture",
        "",
        group_map=load_json(root / "groups.json"),
        layer_map=load_json(root / "layers-step7.json"),
        step=7,
    )
    report["example"] = True
    (root / "analysis.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    out = root / "report.html"
    out.write_text(document(report, interactive=True), encoding="utf-8")
    print(out.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_directory", type=Path, nargs="?")
    parser.add_argument(
        "--report", action="store_true", help="Analyze synthetic Step 7 and print the HTML path"
    )
    args = parser.parse_args()
    if not args.report and args.new_directory is None:
        parser.error("Specify a new directory or --report")
    try:
        folder = args.new_directory or Path(tempfile.mkdtemp(prefix="fsdp-demo-")) / "demo"
        build(folder)
        if args.report:
            demo_report(folder)
    except (OSError, ValueError, sqlite3.Error) as exc:
        parser.error(str(exc))
