"""Measure the evidence for prefetching, without estimating counterfactual time."""

from collections import Counter, defaultdict
from statistics import median

from . import exposure
from .timeline import length


def pair_copies(markers, steps):
    """Pair one gather with one copy-out, never crossing a step or another gather."""
    groups = defaultdict(list)
    for m in markers:
        if m.kind in ("all_gather", "all_gather_copy_out") and m.module and m.thread is not None:
            groups[m.thread, m.module, m.mesh_size].append(m)
    matches = {}
    for seq in groups.values():
        seq.sort(key=lambda m: (m.start, m.end))
        # Require an unambiguous alternating pair. Two gathers or two copy-outs
        # in succession may indicate missing events, prefetch reuse or re-entry.
        for i, (m, n) in enumerate(zip(seq, seq[1:])):
            if (
                m.kind != "all_gather"
                or n.kind != "all_gather_copy_out"
                or not m.start < m.end <= n.start < n.end
            ):
                continue
            if i and seq[i - 1].kind == "all_gather":
                continue
            if i + 2 < len(seq) and seq[i + 2].kind == "all_gather_copy_out":
                continue
            if not any(s["start_ns"] <= m.start and n.end <= s["end_ns"] for s in steps):
                continue
            matches[m] = n
    return matches


def measure(row, compute, uncovered, lo, hi):
    """Per-instance totals. Concurrent events can each have shared exposure."""
    overlap = compute.length(lo, hi)
    exposed = uncovered.length(lo, hi)
    row["compute_overlap_ns"] = overlap
    row["shared_exposed_ns"] = exposed - row["exclusive_ns"]
    row["unclassified_ns"] = hi - lo - overlap - exposed
    if min(row["shared_exposed_ns"], row["unclassified_ns"]) < 0:
        raise ValueError("Inconsistent collective interval attribution")


def timeline(row, compute, shared, exclusive):
    """Ordered spans within one complete prefetch, preserving even sub-µs intervals."""
    a, b = row["start_ns"], row["end_ns"]
    spans = [(x, y, "compute") for x, y in compute.intersections(a, b)]
    spans.extend((x, y, "shared") for x, y in shared.intersections(a, b))
    spans.extend((x, y, "exclusive") for x, y in exclusive)
    prev = a
    parts = []
    for lo, hi, kind in sorted(spans):
        if lo < prev or hi > b:
            raise ValueError("Invalid prefetch timeline")
        if lo > prev:
            parts.append(["other", lo - prev])
        parts.append([kind, hi - lo])
        prev = hi
    if prev < b:
        parts.append(["other", b - prev])
    for name, key in (
        ("exclusive", "exclusive_ns"),
        ("shared", "shared_exposed_ns"),
        ("compute", "compute_overlap_ns"),
        ("other", "unclassified_ns"),
    ):
        if sum(v for k, v in parts if k == name) != row[key]:
            raise ValueError("Prefetch timeline disagrees with totals")
    return parts


def summarize(rows, markers, start, end):
    complete = [r for r in rows if r["kind"] == "AG" and r["module"] and not r["clipped"]]
    groups = []
    for direction in ("forward", "backward"):
        triggers = sum(
            m.kind == direction + "_prefetch" and start <= m.start < m.end <= end for m in markers
        )
        active = [r for r in complete if r.get("prefetch") == direction]
        if not active and not triggers:
            continue
        leads = [r["host_lead_ns"] for r in active if "host_lead_ns" in r]
        gaps = [r["copy_gap_ns"] for r in active if "copy_gap_ns" in r]
        if active:
            top = max(active, key=lambda x: x["exclusive_ns"])
            worst = [
                r["op"]
                for r in active
                if r["exclusive_ns"] == top["exclusive_ns"] and r["exclusive_ns"] > 0
            ]
        else:
            worst = []
        totals = {
            k: sum(r[k] for r in active)
            for k in (
                "in_window_ns",
                "compute_overlap_ns",
                "exclusive_ns",
                "shared_exposed_ns",
                "unclassified_ns",
            )
        }
        shared = Counter()
        for row in active:
            for item in row["shared_with"]:
                shared[tuple((m["group"], m["op"]) for m in item["members"])] += item["shared_ns"]
        groups.append(
            dict(
                direction=direction,
                union_ns=length((r["start_ns"], r["end_ns"]) for r in active),
                shared_with=exposure.peers(shared),
                marker_count=triggers,
                ag_count=len(active),
                host_pairs=len(leads),
                host_lead_median_ns=median(leads) if leads else None,
                device_pairs=len(gaps),
                copy_gap_median_ns=median(gaps) if gaps else None,
                copy_gap_min_ns=min(gaps) if gaps else None,
                largest_exclusive_ops=worst,
                **totals,
            )
        )
    return dict(
        complete_named_ag=len(complete),
        matched_prefetch=sum(g["ag_count"] for g in groups),
        groups=groups,
    )
