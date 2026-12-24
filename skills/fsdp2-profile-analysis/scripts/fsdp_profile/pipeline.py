"""Coordinate an Ascend analysis, failing closed if time or device checks disagree."""

import collections

from . import ascend_links, communication, exposure, fsdp, memory, signatures, timing, triage, windows, workload
from .ascend import (
    bounds,
    comm_groups,
    database,
    event_stats,
    events,
    exports,
    kernels,
    official_intervals,
    rank_of,
    summaries,
    table_exists,
    validate_group_map,
)
from .timeline import NS, clipped, length, ns, official_partition


def analyze(
    folder, begin, finish, scope, note, group_map=None, origin_ns=None, layer_map=None, step=None
):
    group_map = {} if group_map is None else group_map
    validate_group_map(group_map)
    db = database(folder)
    try:
        steps = bounds(db)
        warnings = []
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
            begin, finish = (start - origin) / NS, (end - origin) / NS
        else:
            start, end = origin + ns(begin, NS), origin + ns(finish, NS)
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
        ops = ascend_links.operations(db, names, start, end, device)
        detail, cycles = windows.diagnose(
            tracks,
            markers,
            steps,
            origin,
            start,
            end,
            ops,
            group_map,
            has_ops=table_exists(db, "COMMUNICATION_OP"),
        )
        launches, copy_times, context = ascend_links.collect(
            db,
            ops,
            names,
            device,
            [m for m in fsdp_markers if m.kind == "all_gather_copy_out"],
        )
        segments, partners = exposure.split_exposure(
            ops, tracks.get("COMM_NOT_OVERLAP_COMP", []), start, end
        )
        detail["alltoallv_context"] = exposure.exchange_context(ops, segments, context, cycles)
        detail["fsdp2"] = fsdp.analyze(
            fsdp_markers,
            ops,
            tracks,
            start,
            end,
            origin,
            rank_of(folder),
            layer_map,
            cycles=cycles,
            steps=steps,
            launches=launches,
            copy_times=copy_times,
            segments=segments,
            partners=partners,
        )
        for row, parts in zip(detail["micro_steps"], detail["fsdp2"]["micro_exposure"]):
            if (
                abs(
                    sum(v for k, v in parts.items() if k.endswith("_ns"))
                    - row["uncovered_communication"] * NS
                )
                > 0.5
            ):
                raise ValueError("FSDP micro-step exposure mismatch")
        if sum(detail["fsdp2"]["exposure"].values()) != length(
            clipped(tracks.get("COMM_NOT_OVERLAP_COMP", []), start, end)
        ):
            raise ValueError("FSDP event exposure does not conserve uncovered time")
        detail["validation"] = timing.crosscheck(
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
        report["communication"] = communication.collect(
            db, names, start, end,
            clipped(tracks.get("COMM_NOT_OVERLAP_COMP", []), start, end),
            launches=launches, stages=detail.get("segments", ()),
        )
        report["memory"] = memory.collect(db, names, folder, device, start, end)
        report["workload"] = workload.collect(db, names, start, end, gaps)
        signatures.enrich(db, names, start, end, report["workload"])
        if not top and not report["workload"].get("operators"):
            warnings.append("Device hotspots unavailable in selected window.")
        report["checks"] = triage.checks(report)
        return report
    finally:
        if db:
            db.close()


def rank_summary(root, timing_path, step):
    if timing_path:
        records = list(timing.read_timing(timing_path))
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
            records.append(timing.timing_row(rank, selected[0]))
    return timing.compare_ranks(records, step)
