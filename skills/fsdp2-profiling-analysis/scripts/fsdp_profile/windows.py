"""Training windows, marker envelopes, and group-level exposure."""

from bisect import bisect_right
from collections import Counter
from statistics import median

from .timeline import KEYS, NS, TRACKS, Track
from .timeline import merge as union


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


def diagnose(tracks, markers, steps, origin, start, end, operations, labels, *, has_ops):
    cycles = marker_cycles(markers, steps, start, end)
    rows = measure(cycles, tracks, origin)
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
    segments = summarize(cycles, markers, steps, tracks, ops, track, start, end, origin, labels)
    if segments and sum(x["exposed_ns"] for x in segments) != round(attr["total_s"] * NS):
        raise ValueError("Step exposure disagrees with time segments")
    return dict(
        micro_steps=rows, micro_summary=cycle_summary(rows), attribution=attr, segments=segments
    ), cycles


def summarize(cycles, markers, steps, tracks, operations, intervals, start, end, origin, labels):
    """Partition on observed boundaries only. Never infer a checkpoint from duration."""
    cuts = {start, end}
    changes = {}

    def add(a, b, key):
        a, b = max(a, start), min(end, b)
        if a < b:
            cuts.update((a, b))
            changes.setdefault(a, []).append((1, key))
            changes.setdefault(b, []).append((-1, key))

    for i, (_, a, b, c) in enumerate(cycles, 1):
        add(a, b, ("forward", i))
        add(b, c, ("backward", i))
    for a, b in union((a, b) for a, b, k in markers if k == "O"):
        add(a, b, ("optimizer", None))
    if not changes:
        return []
    boundaries = set()
    for step in steps:
        for t in (step["start_ns"], step["end_ns"]):
            if start < t < end:
                boundaries.add(t)
    times = sorted(cuts | boundaries)
    spans = []
    active = set()
    for a, b in zip(times, times[1:]):
        for delta, key in sorted(changes.get(a, ())):
            if delta > 0:
                active.add(key)
            else:
                active.discard(key)
        kind, index = (
            next(iter(active)) if len(active) == 1 else ("ambiguous" if active else "outside", None)
        )
        spans.append(
            dict(
                kind=kind,
                index=index,
                start_ns=a,
                end_ns=b,
                start_s=(a - origin) / NS,
                end_s=(b - origin) / NS,
            )
        )
    grouped = [(x["kind"], x["start_ns"], x["start_ns"], x["end_ns"]) for x in spans]
    _, buckets = attribute(intervals, operations, grouped, labels)
    measures = [Track(tracks.get(key, ())) for key in TRACKS]
    for i, (row, pieces) in enumerate(zip(spans, buckets)):
        a, b = row["start_ns"], row["end_ns"]
        if (
            row["kind"] == "outside"
            and 0 < i < len(spans) - 1
            and a not in boundaries
            and b not in boundaries
            and spans[i - 1]["kind"] == spans[i + 1]["kind"] == "optimizer"
        ):
            row["kind"] = "between_optimizers"
        values = [t.length(a, b) for t in measures]
        row.update(dict(zip(("compute_ns", "exposed_ns", "free_ns"), values)))
        row["unclassified_ns"] = b - a - sum(values)
        row["buckets"] = pieces
        if (
            sum(round(x["seconds"] * NS) for x in pieces) != row["exposed_ns"]
            or row["unclassified_ns"] < 0
        ):
            raise ValueError("Stage exposure mismatch")
    return spans
