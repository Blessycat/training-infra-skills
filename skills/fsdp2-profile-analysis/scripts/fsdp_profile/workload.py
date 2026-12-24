"""Windowed Host correlations and device work from an Ascend profiler DB.

All intervals are half-open integer ns. A Host scope can enclose other scopes,
and several kernels can run concurrently. Never add their individual unions or
interpret an intersection as recoverable time.
"""

from array import array
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from heapq import merge, nlargest
from itertools import chain
from operator import itemgetter

from .ascend_links import columns
from .timeline import NS, Track, clipped

MS = 1_000_000
_CHUNK = 16_384  # interval pairs, regardless of export size


def _label(names, key):
    value = names.get(key, key if isinstance(key, str) else None)
    return value if isinstance(value, str) and value.strip() else None


def _pairs(data, start, stop):
    for i in range(start, stop, 2):
        yield data[i], data[i + 1]


class _FreeTrack(Track):
    """Reuse the pipeline's already clipped, ordered and disjoint pair list."""

    def __init__(self, free, lo, hi):
        if isinstance(free, (list, tuple)) and all(
            lo <= a < b <= hi and (i == 0 or free[i - 1][1] < a)
            for i, (a, b) in enumerate(free)
        ):
            self.pairs = free
            self.ends = [b for _, b in free]
        else:
            super().__init__(clipped(free, lo, hi))


class _Intervals:
    """In-memory exact unions without asking SQLite to sort large profiler tables."""

    __slots__ = ("data", "ordered")

    def __init__(self):
        self.data = array("q")
        self.ordered = True

    def add(self, a, b):
        data = self.data
        if data:
            if a < data[-2]:
                self.ordered = False
            elif a <= data[-1]:
                data[-1] = max(data[-1], b)
                return
        data.append(a)
        data.append(b)

    def union(self):
        data = self.data
        if self.ordered:
            yield from _pairs(data, 0, len(data))
            return
        # Sort in bounded runs, reusing the packed buffers. The heap retains
        # just one pair per run even for a single very frequent kernel name.
        runs = []
        for i in range(0, len(data), 2 * _CHUNK):
            j = min(i + 2 * _CHUNK, len(data))
            chunk = sorted(_pairs(data, i, j))
            data[i:j] = array("q", chain.from_iterable(chunk))
            del chunk
            runs.append(_pairs(data, i, j))
        pairs = merge(*runs)
        left, right = next(pairs)
        for a, b in pairs:
            if a > right:
                yield left, right
                left = a
            right = max(b, right)
        yield left, right


def _host(db, names, lo, hi, free, samples):
    """Scan one API table at a time, with no SQLite sorter or per-call tuples."""
    rows = []
    sample_track = Track(pair for pair in free.pairs if pair[1] in samples)
    hits = defaultdict(Counter)
    for source in ("PYTORCH_API", "CANN_API"):
        if not {"startNs", "endNs", "name"} <= columns(db, source):
            continue
        stats = {}
        # Framework timestamps may be decimal TEXT.
        query = f"""SELECT CAST(startNs AS INTEGER), CAST(endNs AS INTEGER), name
                    FROM {source}
                    WHERE CAST(startNs AS INTEGER) < ? AND CAST(endNs AS INTEGER) > ?"""
        for a, b, key in db.execute(query, (hi, lo)):
            name = _label(names, key)
            if not name or a >= b:
                continue
            a, b = max(lo, a), min(hi, b)
            if name not in stats:
                stats[name] = [0, 0, _Intervals()]
            stat = stats[name]
            stat[0] += 1
            i = bisect_right(free.ends, a)
            if i < len(free.ends) and free.pairs[i][0] < b:
                stat[1] += 1
            stat[2].add(a, b)
        stat = None
        while stats:
            name, (count, overlaps, intervals) = stats.popitem()
            union = common = 0
            for a, b in intervals.union():
                union += b - a
                if not overlaps:
                    continue
                i = bisect_right(free.ends, a)
                if i == len(free.ends) or free.pairs[i][0] >= b:
                    continue
                common += free.length(a, b)
                for left, right in sample_track.intersections(a, b):
                    end = sample_track.ends[bisect_right(sample_track.ends, left)]
                    hits[end][source, name] += right - left
            rows.append(dict(name=name, source=source, count=count, overlap_count=overlaps,
                             union_s=union / NS, free_s=common / NS))
            del intervals
    for end, counts in hits.items():
        evidence = [dict(source=s, name=n, free_s=t / NS)
                    for (s, n), t in counts.most_common(12)]
        samples[end]["api_evidence"] = evidence
        samples[end]["apis"] = [x["name"] for x in evidence]
    return sorted(rows, key=lambda x: (-x["free_s"], -x["union_s"], x["name"]))


def _fallback(db, table, key, fields):
    """Standard exports use indexed PK joins. Map unindexed legacy tables once."""
    primary = [r[1] for r in db.execute(f"PRAGMA table_info({table})") if r[5]]
    if primary == [key]:
        return None
    lookup = {}
    for row in db.execute(f"SELECT {key},{fields} FROM {table}"):
        k = row[0]
        if k is not None:
            lookup[k] = (None, None, None) if k in lookup else row[1:]
    return lookup


def _task_rows(db, lo, hi, with_free):
    """Stream one merged cursor. Do not query the DB once per gap or kernel."""
    task = columns(db, "TASK")
    info = columns(db, "COMPUTE_TASK_INFO")
    if not ({"startNs", "endNs", "globalTaskId"} <= task and {"globalTaskId", "name"} <= info):
        return
    params = [hi, lo]
    device_filter = ""
    if "deviceId" in task:
        if "deviceId" in columns(db, "OVERLAP_ANALYSIS"):
            # official_intervals() has already validated a single device.
            device = db.execute("SELECT deviceId FROM OVERLAP_ANALYSIS LIMIT 1").fetchone()
            if not device or device[0] is None:
                return
            device_filter = "AND t.deviceId=?"
            params.append(device[0])
        else:
            first, last = db.execute("SELECT MIN(deviceId),MAX(deviceId) FROM TASK").fetchone()
            if first != last:
                return
    shapes = "NULL"
    dtype = "NULL"
    if "inputShapes" in info:
        shapes = "inputShapes"
    for field in ("inputDataTypes", "inputDtypes"):
        if field in info:
            dtype = field
            break
    metadata = _fallback(db, "COMPUTE_TASK_INFO", "globalTaskId", f"name,{shapes},{dtype}")
    info_join = ""
    info_fields = "t.globalTaskId,NULL,NULL"
    if metadata is None:
        info_join = "LEFT JOIN COMPUTE_TASK_INFO i ON i.globalTaskId=t.globalTaskId"
        info_fields = ",".join("i." + x if x != "NULL" else x for x in ("name", shapes, dtype))
    launch, join = "NULL,NULL,NULL", ""
    api = None
    if (with_free and "connectionId" in task and
            {"connectionId", "startNs", "endNs", "name"} <= columns(db, "CANN_API")):
        api = _fallback(db, "CANN_API", "connectionId",
                        "CAST(startNs AS INTEGER),CAST(endNs AS INTEGER),name")
        if api is None:
            join = "LEFT JOIN CANN_API c ON t.connectionId=c.connectionId AND t.connectionId>=0"
            launch = "CAST(c.startNs AS INTEGER),CAST(c.endNs AS INTEGER),c.name"
        else:
            launch = "CASE WHEN t.connectionId>=0 THEN t.connectionId END,NULL,NULL"
    # Unnamed tasks still participate in ties on the Free boundary.
    query = f"""SELECT CAST(t.startNs AS INTEGER), CAST(t.endNs AS INTEGER),
                       {info_fields}, {launch}
                FROM TASK t {info_join} {join}
                WHERE CAST(t.startNs AS INTEGER) < ? AND CAST(t.endNs AS INTEGER) > ?
                      AND CAST(t.startNs AS INTEGER) < CAST(t.endNs AS INTEGER)
                      {device_filter}"""
    cursor = db.execute(query, params)
    if metadata is None and api is None:
        yield from cursor
        return
    missing = (None, None, None)
    for row in cursor:
        info = row[2:5] if metadata is None else metadata.get(row[2], missing)
        call = row[5:] if api is None else api.get(row[5], missing)
        yield row[:2] + info + call


def _boundary(name, start, end, a, b, lo, sample, stats):
    """Count only an unambiguous TASK starting exactly at the Free end."""
    stats["count"] += 1
    stats["free"] += end - start
    if sample is not None:
        sample.update(next_task=name, next_start_s=(end - lo) / NS, task_gap_ms=0.0)
    if a >= b:
        return
    if a > end:
        stats["late_launch_count"] += 1
        if sample is not None:
            sample["late_launch_count"] = 1
        return
    stats["launch_count"] += 1
    stats["launch_in_gap_count"] += start <= a < end
    stats["pre"] += max(0, a - start)
    stats["post"] += max(0, end - max(start, b))
    overlap = max(0, min(end, b) - max(start, a))
    stats["inside"] += overlap
    if sample is not None:
        sample.update(launch_start_s=(a - lo) / NS, launch_end_s=(b - lo) / NS,
                      launch_in_free_s=overlap / NS)


def _device(db, names, lo, hi, free, samples):
    operators = {}
    following = defaultdict(Counter)
    # Match unsorted task starts against the already sorted Free right edges.
    # False marks a tie or an unnamed task. It cannot become unique again.
    n = len(free.ends)
    first = [None] * n
    launch_a = array("q", [0]) * n
    launch_b = array("q", [0]) * n
    for a, b, key, shape_id, dtype_id, call_a, call_b, call_key in _task_rows(db, lo, hi, n > 0):
        name = _label(names, key)
        i = bisect_left(free.ends, a)
        if i < n and free.ends[i] == a:
            first[i] = name if first[i] is None and name else False
            if first[i] and call_a is not None and call_b is not None:
                launch = _label(names, call_key)
                if launch and (launch == "launch" or launch.startswith("aclrtLaunchKernel")):
                    launch_a[i], launch_b[i] = call_a, call_b
        if not name:
            continue
        if name not in operators:
            operators[name] = (array("Q"), _Intervals(), defaultdict(lambda: [0, 0]))
        durations, intervals, variants = operators[name]
        start, end = max(lo, a), min(hi, b)
        duration = end - start
        durations.append(duration)
        intervals.add(start, end)
        shape, dtype = _label(names, shape_id), _label(names, dtype_id)
        if shape or dtype:
            signature = variants[shape, dtype]
            signature[0] += 1
            signature[1] += duration
    for i, name in enumerate(first):
        if name:
            a, b = free.pairs[i]
            _boundary(name, a, b, launch_a[i], launch_b[i], lo, samples.get(b), following[name])
    del first, launch_a, launch_b
    rows = []
    while operators:
        name, (durations, intervals, variants) = operators.popitem()
        union = sum(b - a for a, b in intervals.union())
        del intervals
        count, total = len(durations), sum(durations)
        # Nearest-rank P95 equals the smallest of the largest floor(n/20)+1
        # values. Avoid expanding a high-frequency kernel's whole packed array.
        p95 = nlargest(count // 20 + 1, durations)[-1]
        signatures = [
            dict(shape=shape, dtype=dtype, count=c, sum_s=t / NS, mean_ms=t / c / MS)
            for (shape, dtype), (c, t) in nlargest(3, variants.items(), key=itemgetter(1))
        ]
        top = signatures[0] if signatures else dict(shape=None, dtype=None, count=0)
        rows.append(dict(name=name, count=count, sum_s=total / NS, union_s=union / NS,
                         mean_ms=total / count / MS,
                         p95_ms=p95 / MS,
                         shape=top["shape"], dtype=top["dtype"], signatures=signatures,
                         signature_count=top["count"], signature_variants=len(variants)))
    links = [dict(name=name, count=s["count"], free_s=s["free"] / NS,
                  launch_count=s["launch_count"], launch_in_gap_count=s["launch_in_gap_count"],
                  late_launch_count=s["late_launch_count"], pre_launch_free_s=s["pre"] / NS,
                  launch_in_free_s=s["inside"] / NS, post_launch_free_s=s["post"] / NS)
             for name, s in following.items()]
    return (sorted(rows, key=lambda x: (-x["union_s"], x["name"])),
            sorted(links, key=lambda x: (-x["free_s"], x["name"])))


def collect(db, names, lo, hi, free):
    """All API/compute groups and Free bins, plus the twenty longest gaps.

    Gap timestamps are relative to lo. Count, mean and nearest-rank p95 use
    clipped tasks. The leading signature describes only signature_count calls.
    Launch breakdowns cover only launch_count accepted boundary links.
    """
    free = _FreeTrack(free, lo, hi)
    bins = [[0, 0] for _ in range(4)]
    for a, b in free.pairs:
        bucket = bins[bisect_right((MS, 10 * MS, 100 * MS), b - a)]
        bucket[0] += 1
        bucket[1] += b - a
    labels = ("<1 ms", "1–10 ms", "10–100 ms", "≥100 ms")
    samples = {
        b: dict(start_s=(a - lo) / NS, end_s=(b - lo) / NS, duration_s=(b - a) / NS,
                next_task=None, next_start_s=None, task_gap_ms=None, apis=[], api_evidence=[],
                launch_start_s=None, launch_end_s=None, launch_in_free_s=None, late_launch_count=0)
        for a, b in nlargest(20, free.pairs, key=lambda pair: pair[1] - pair[0])
    }
    apis, operators, tasks = [], [], []
    if db is not None:
        apis = _host(db, names, lo, hi, free, samples)
        operators, tasks = _device(db, names, lo, hi, free, samples)
    return dict(apis=apis, gaps=list(samples.values()), operators=operators, next_tasks=tasks,
                free_bins=[dict(label=label, count=c, seconds=t / NS)
                           for label, (c, t) in zip(labels, bins) if c])
