"""Marker envelopes, exclusive exposed-communication buckets and aligned rank summaries."""

import csv
import math
from bisect import bisect_right
from collections import Counter
from statistics import median

NS = 1_000_000_000
KEYS = ("compute", "uncovered_communication", "free")
TRACKS = ("COMPUTE", "COMM_NOT_OVERLAP_COMP", "FREE")


def union(pairs):
    result = []
    for a, b in sorted(pairs):
        if b <= a:
            continue
        if result and a <= result[-1][1]:
            result[-1][1] = max(result[-1][1], b)
        else:
            result.append([a, b])
    return result


def marker_cycles(markers, steps, start, end):
    """Split on forward after backward, independent of absolute event durations."""
    backward = union((a, b) for a, b, k in markers if k == "B")
    starts = [a for a, _ in backward]
    events = [(a, b, "B") for a, b in backward]
    for a, b, k in markers:
        if k == "B" or b <= a:
            continue
        idx = bisect_right(starts, a) - 1
        if k == "F" and idx >= 0 and a < backward[idx][1]:
            continue  # recomputation
        events.append((a, b, k))
    events.sort()
    cycles = []
    times = [event[0] for event in events]

    def flush(step, anchor, turn, stop):
        if turn is not None and anchor < turn < stop and anchor >= start and stop <= end:
            cycles.append((step["id"], anchor, turn, stop))

    for step in sorted(steps, key=lambda r: r["start_ns"]):
        lo, hi = step["start_ns"], step["end_ns"]
        if hi <= start or lo >= end:
            continue
        anchor, forward_end, turn, stop = lo, None, None, None

        for a, b, kind in events[bisect_right(times, lo - 1) : bisect_right(times, hi - 1)]:
            if b > hi:
                if kind == "B":
                    turn = None
                break
            if kind == "O":
                flush(step, anchor, turn, stop)
                anchor, forward_end, turn, stop = max(anchor, b), None, None, None
            elif kind == "F":
                if turn is not None:
                    flush(step, anchor, turn, stop)
                    anchor, forward_end, turn, stop = stop, None, None, None
                forward_end = max(forward_end or b, b)
            elif forward_end is None:
                anchor = max(anchor, b)  # orphan backward at start
            elif a < forward_end:
                forward_end, turn, stop, anchor = None, None, None, b
            else:
                if turn is None:
                    turn = a
                stop = b
        flush(step, anchor, turn, stop)
    if any(cur[1] < prev[3] for prev, cur in zip(cycles, cycles[1:])):
        raise ValueError("Overlapping profiler steps cannot define unique micro-steps.")
    return cycles


def measure(cycles, tracks, origin):
    """Integrate each track over sorted, disjoint marker windows in one pass."""
    intervals = [union(tracks.get(t, [])) for t in TRACKS]
    cursors = [0] * len(intervals)

    def span(a, b):
        values = {}
        for i, pairs in enumerate(intervals):
            j = cursors[i]
            while j < len(pairs) and pairs[j][1] <= a:
                j += 1
            cursors[i] = j
            total = 0
            while j < len(pairs) and pairs[j][0] < b:
                x, y = pairs[j]
                total += max(0, min(b, y) - max(a, x))
                j += 1
            values[KEYS[i]] = total / NS
        return values

    rows = []
    for i, (step, a, b, c) in enumerate(cycles, 1):
        fwd, bwd = span(a, b), span(b, c)
        rows.append(
            dict(
                index=i,
                step=step,
                start_s=(a - origin) / NS,
                backward_start_s=(b - origin) / NS,
                end_s=(c - origin) / NS,
                duration_s=(c - a) / NS,
                forward=fwd,
                backward=bwd,
                **{k: fwd[k] + bwd[k] for k in KEYS},
            )
        )
    return rows


def cycle_summary(rows):
    if not rows:
        return {}
    med = {k: median(r[k] for r in rows) for k in (*KEYS, "duration_s")}
    top = max(rows, key=lambda r: r["uncovered_communication"])
    base = med["uncovered_communication"]
    return {
        "median_s": med,
        "max_uncovered_index": top["index"],
        "max_to_median": top["uncovered_communication"] / base if base else None,
    }


def attribute(uncovered, operations, cycles, labels):
    """Sweep integer ns. Count a simultaneous combination ONCE, including unmapped time."""
    edges = []
    for a, b in union(uncovered):
        edges.extend(((a, 1, None), (b, -1, None)))
    for a, b, group, op in operations:
        if b < a:
            raise ValueError("Negative COMMUNICATION_OP duration")
        if a != b:
            edges.extend(((a, 1, (group, op)), (b, -1, (group, op))))
    for _, a, b, c in cycles:
        edges.extend((t, 0, None) for t in (a, b, c))
    active = Counter()
    exposed = 0
    prev = None
    total = Counter()
    micro = [Counter() for _ in cycles]
    cursor = 0
    for t, delta, name in sorted(edges, key=lambda e: e[0]):
        if exposed and t > prev:
            bucket = tuple(sorted(active))
            total[bucket] += t - prev
            while cursor < len(cycles) and cycles[cursor][3] <= prev:
                cursor += 1
            if cursor < len(cycles) and cycles[cursor][1] <= prev:
                micro[cursor][bucket] += t - prev
        if name is None:
            exposed += delta
        else:
            active[name] += delta
            if not active[name]:
                del active[name]
        prev = t

    def buckets(counts):
        return [
            dict(
                seconds=value / NS,
                members=[
                    {"group": group, "op": op, "label": labels.get(group, {}).get("label")}
                    for group, op in names
                ],
            )
            for names, value in counts.most_common()
        ]

    return (
        {
            "total_s": sum(total.values()) / NS,
            "unassigned_s": total[()] / NS,
            "concurrent_s": sum(v for k, v in total.items() if len(k) > 1) / NS,
            "buckets": buckets(total),
        },
        [buckets(v) for v in micro],
    )


def diagnose(db, tracks, markers, steps, origin, start, end, operations, labels):
    cycles = marker_cycles(markers, steps, start, end)
    rows = measure(cycles, tracks, origin)
    has_ops = db.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='COMMUNICATION_OP'"
    ).fetchone()
    ops = [
        (max(x.start, start), min(x.end, end), x.group, x.name.split("__")[0]) for x in operations
    ]
    track = [
        (max(a, start), min(b, end))
        for a, b in tracks.get("COMM_NOT_OVERLAP_COMP", [])
        if a < end and b > start
    ]
    attr, pieces = attribute(track, ops, cycles, labels)
    attr["op_table_present"] = bool(has_ops)
    for r, piece in zip(rows, pieces):
        r["buckets"] = piece
        if abs(sum(v["seconds"] for v in piece) - r["uncovered_communication"]) > 1e-8:
            raise ValueError("Micro-step attribution mismatch")
    attr["outside_micro_s"] = (
        max(0.0, attr["total_s"] - sum(r["uncovered_communication"] for r in rows))
        if rows
        else None
    )
    return dict(micro_steps=rows, micro_summary=cycle_summary(rows), attribution=attr), cycles


def csv_seconds(row, key):
    v = float(row[key]) / 1e6
    if not math.isfinite(v) or v < 0:
        raise ValueError("Invalid step_trace_time.csv value: " + key)
    return v


def timing_row(rank, record):
    """Torch NPU Stage may exclude receive bubbles. Keep both quantities."""
    row = dict(
        rank=rank,
        step=record["Step"],
        **{
            field: csv_seconds(record, col)
            for field, col in zip(
                ("duration_s", *KEYS),
                ("Stage", "Computing", "Communication(Not Overlapped)", "Free"),
            )
        },
    )
    row["bubble_s"] = csv_seconds(record, "Bubble") if "Bubble" in record else None
    if "Communication" in record:
        total = csv_seconds(record, "Communication")
        overlap = total - row["uncovered_communication"]
        if overlap < -1e-6 or (
            "Overlapped" in record and abs(csv_seconds(record, "Overlapped") - overlap) > 2e-6
        ):
            raise ValueError("Inconsistent Communication / Overlapped in step_trace_time.csv")
    row["native_csv"] = True
    return row


def crosscheck(steps, start, end, tracks, records, partition, device):
    """Compare touched *whole* steps, never slice a summary to a partial window."""
    result = dict(status="unavailable", checked=[], missing=[], mismatches=[])
    if not records or not steps:
        return result
    for step in steps:
        lo, hi, i = step["start_ns"], step["end_ns"], str(step["id"])
        if lo >= end or hi <= start:
            continue
        matches = [
            r
            for r in records
            if str(r.get("Step", "")).strip() == i
            and str(r.get("Device_id", device)).strip() == str(device)
        ]
        if not matches:
            result["missing"].append(i)
            continue
        if len(matches) != 1:
            raise ValueError("Duplicate device/Step in step_trace_time.csv")
        row = matches[0]
        metrics, _ = partition(tracks, lo, hi)
        expected = {
            "Computing": metrics["compute"]["seconds"],
            "Communication(Not Overlapped)": metrics["uncovered_communication"]["seconds"],
            "Free": metrics["free"]["seconds"],
            "Communication": metrics["communication_union_seconds"],
            "Overlapped": metrics["overlap_seconds"],
        }
        # Some versions attribute an entire interval to the step where it starts.
        # Record that difference explicitly instead of silently changing our denominator.
        by_start = {
            k: sum(b - a for a, b in tracks.get(t, ()) if lo <= a < hi) / NS
            for k, t in zip(expected, (*TRACKS, "COMMUNICATION"))
        }
        by_start["Overlapped"] = (
            by_start["Communication"] - by_start["Communication(Not Overlapped)"]
        )
        fields = {k: csv_seconds(row, k) for k in expected if k in row}
        if not fields:
            raise ValueError("No recognized columns in step_trace_time.csv")

        def differs(ref, fields):
            return [k for k, v in fields.items() if abs(v - ref[k]) > 1.000001e-6]

        diff = differs(expected, fields)
        method = "clipped"
        if diff and not differs(by_start, fields):
            method = "by_event_start"
        elif diff:
            result["mismatches"].append(dict(step=i, fields=diff))
        result["checked"].append(dict(step=i, fields=list(fields), method=method))
    if result["mismatches"]:
        result["status"] = "mismatch"
    elif result["checked"]:
        result["status"] = (
            "partial"
            if result["missing"] or any(len(x["fields"]) < 5 for x in result["checked"])
            else "matched"
        )
    return result


def read_timing(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            yield {
                k: r[col]
                for k, col in zip(
                    ("rank", "step", "duration_s", *KEYS),
                    (
                        "rank",
                        "step",
                        "stage_s",
                        "computing_s",
                        "communication_not_overlapped_s",
                        "free_s",
                    ),
                )
            }


def compare_ranks(records, step):
    """Rank comparisons require a common profiler step; total and breakdown are distinct."""
    records = list(records)
    by_rank = {}
    for r in records:
        rank = int(r["rank"])
        if rank < 0:
            raise ValueError("Invalid rank ID")
        if rank not in by_rank:
            by_rank[rank] = None
        if str(r["step"]).strip() != str(step):
            continue
        if by_rank[rank] is not None:
            raise ValueError(f"Duplicate Rank {rank} for step {step}")
        row = {k: float(r[k]) for k in ("duration_s", *KEYS)}
        if not all(math.isfinite(v) and v >= 0 for v in row.values()) or not row["duration_s"]:
            raise ValueError("Invalid rank timing")
        row["bubble_s"] = float(r["bubble_s"]) if r.get("bubble_s") is not None else None
        if row["bubble_s"] is not None and (
            not math.isfinite(row["bubble_s"]) or row["bubble_s"] < 0
        ):
            raise ValueError("Invalid Bubble")
        tolerance = 0.000003 if r.get("native_csv") else min(0.002001, 0.01 * row["duration_s"])
        if abs(sum(row[k] for k in KEYS) - row["duration_s"] - (row["bubble_s"] or 0)) > tolerance:
            raise ValueError(f"Rank {rank} has inconsistent three-track times")
        by_rank[rank] = dict(rank=rank, **row)
    if len(by_rank) < 2 or None in by_rank.values():
        raise ValueError("Need at least two ranks with a shared step and no missing rows")
    rows = sorted(by_rank.values(), key=lambda r: (r["duration_s"], r["rank"]))
    med = {k: median(r[k] for r in rows) for k in ("duration_s", *KEYS)}
    mad = median(abs(r["duration_s"] - med["duration_s"]) for r in rows)
    threshold = max(3 * 1.4826 * mad if len(rows) >= 4 else 0, 0.05 * med["duration_s"], 0.002)
    for r in rows:
        delta = r["duration_s"] - med["duration_s"]
        r["delta_pct"] = 100 * delta / med["duration_s"]
        r["delta_s"] = {k: r[k] - med[k] for k in KEYS}
        r["status"] = (
            "slow_candidate"
            if delta > threshold
            else "fast_candidate"
            if delta < -threshold
            else "within_range"
        )
        r["largest_excess"] = (
            max(KEYS, key=r["delta_s"].get) if max(r["delta_s"].values()) > 0 else None
        )
    maxima = {}
    for k in KEYS:
        top = max(r[k] for r in rows)
        maxima[k] = sorted(r["rank"] for r in rows if r[k] == top)
    return dict(
        step=str(step),
        rows=rows,
        median_s=med,
        threshold_s=threshold,
        spread_s=rows[-1]["duration_s"] - rows[0]["duration_s"],
        component_range_s={k: max(r[k] for r in rows) - min(r[k] for r in rows) for k in KEYS},
        component_max={
            k: leaders[0] if len(leaders) == 1 else None for k, leaders in maxima.items()
        },
        component_max_ranks=maxima,
    )
