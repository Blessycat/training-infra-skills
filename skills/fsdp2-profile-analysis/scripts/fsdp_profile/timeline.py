"""Exact integer intervals shared by every input adapter."""

from bisect import bisect_right
from decimal import Decimal, DecimalException

NS = 1_000_000_000
KEYS = ("compute", "uncovered_communication", "free")
TRACKS = ("COMPUTE", "COMM_NOT_OVERLAP_COMP", "FREE")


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
    return "good" if percent <= 10 else ("attention" if percent > 20 else "observe")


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


class Track:
    """Length of intersections with a union of half-open integer intervals."""

    def __init__(self, pairs):
        self.pairs = merge(pairs)
        self.ends = [b for _, b in self.pairs]

    def intersections(self, a, b):
        if a >= b:
            return
        i = bisect_right(self.ends, a)
        while i < len(self.pairs) and self.pairs[i][0] < b:
            x, y = self.pairs[i]
            yield max(x, a), min(y, b)
            i += 1

    def length(self, a, b):
        return sum(y - x for x, y in self.intersections(a, b))
