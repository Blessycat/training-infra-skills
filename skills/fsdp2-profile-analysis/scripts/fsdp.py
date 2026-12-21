"""FSDP2 host markers and conservative links to individual device collectives."""

import re
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass

from diagnostics import NS, union

# _with_fqn may append a mesh size. This is not a process group identifier.
_MARKER = re.compile(
    r"FSDP::(pre_forward|post_forward|pre_backward|post_backward_reshard|"
    r"post_backward_reduce|post_backward_rs_wait|all_gather|all_gather_copy_out)"
    r"(?: \((.+)\))?(?: \[pg=(\d+)\])?"
)
_PREFETCH = re.compile(r"FSDP::(forward|backward)_prefetch for (.+)")


@dataclass(frozen=True)
class Marker:
    start: int
    end: int
    thread: object
    kind: str
    module: str
    mesh_size: str = ""


def marker(a, b, thread, name):
    m = _MARKER.fullmatch(name)
    if m:
        kind, module, size = m.groups()
    else:
        m = _PREFETCH.fullmatch(name)
        if not m:
            return None
        direction, module = m.groups()
        kind, size = direction + "_prefetch", ""
    if b < a:
        raise ValueError("Negative FSDP marker duration")
    if module in (None, "None"):
        module = ""
    return Marker(a, b, thread, kind, module.strip(), size or "")


def host_summary(markers, start, end):
    by_key = defaultdict(list)
    for m in markers:
        if m.start < end and m.end > start and m.end > m.start:
            by_key[m.module, m.kind, m.mesh_size].append((max(m.start, start), min(m.end, end)))
    return [
        dict(
            module=name or None,
            marker=kind,
            mesh_size=int(size) if size else None,
            count=len(times),
            sum_s=sum(b - a for a, b in times) / NS,
            union_s=sum(b - a for a, b in union(times)) / NS,
        )
        for (name, kind, size), times in sorted(by_key.items())
    ]


@dataclass(frozen=True)
class Op:
    start: int
    end: int
    group: str
    name: str
    connection: object = None

    @property
    def kind(self):
        key = self.name.split("__")[0].lower().replace("_", "")
        return {
            "hcomallgather": "AG",
            "allgather": "AG",
            "hcclallgather": "AG",
            "hcomreducescatter": "RS",
            "reducescatter": "RS",
            "hcclreducescatter": "RS",
        }.get(key)

    @property
    def identity(self):
        return self.group, self.name, self.start, self.end


def columns(db, table):
    return {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}


def operations(db, names, start, end, device):
    fields = columns(db, "COMMUNICATION_OP")
    if not fields:
        return []
    conn = "connectionId" if "connectionId" in fields else "NULL"
    dev = "deviceId" if "deviceId" in fields else "NULL"
    result = []
    sql = f"SELECT startNs,endNs,groupName,opName,{conn},{dev} FROM COMMUNICATION_OP"
    for a, b, g, n, c, d in db.execute(sql):
        a, b = int(a), int(b)
        if b < a:
            raise ValueError("Negative COMMUNICATION_OP duration")
        if b <= start or a >= end or b == a:
            continue
        if d is not None and str(d) != str(device):
            raise ValueError("COMMUNICATION_OP and OVERLAP_ANALYSIS device IDs differ")
        result.append(Op(a, b, names.get(g, str(g)), names.get(n, str(n)), c))
    return sorted(result, key=lambda op: (op.start, op.end, op.group, op.name))


def automatic_links(db, ops, markers):
    """Use a unique CANN host-device edge inside a compatible same-thread marker.

    PYTORCH_API.connectionId is a different key into CONNECTION_IDS. Never join
    it directly to COMMUNICATION_OP. No nearest-timestamp fallback.
    """
    if not markers or not {"connectionId", "globalTid"} <= columns(db, "CANN_API"):
        return {}
    relevant = {
        op.connection for op in ops if op.kind and type(op.connection) is int and op.connection > 0
    }
    if not relevant:
        return {}
    # A reused ID outside the requested window is ambiguous too.
    counts = Counter(
        c for (c,) in db.execute("SELECT connectionId FROM COMMUNICATION_OP") if c in relevant
    )
    api = defaultdict(list)
    for a, b, t, c in db.execute("SELECT startNs,endNs,globalTid,connectionId FROM CANN_API"):
        if c in relevant:
            api[c].append((int(a), int(b), t))
    by_thread = defaultdict(list)
    for m in markers:
        if (
            type(m.thread) is int
            and m.thread > 0
            and m.kind
            in (
                "all_gather",
                "post_backward_reduce",
                "forward_prefetch",
                "backward_prefetch",
                "pre_forward",
                "pre_backward",
            )
        ):
            by_thread[m.thread].append(m)
    by_conn = {}
    for c, rows in api.items():
        if counts[c] == 1 and len(rows) == 1:
            a, b, t = rows[0]
            if type(t) is int and t > 0 and a < b:
                by_conn[c] = (a, b, t)
    requests = defaultdict(list)
    for idx, op in enumerate(ops):
        if op.connection in by_conn and op.kind:
            a, b, t = by_conn[op.connection]
            if a <= op.start:
                requests[t].append((a, b, idx))
    links = {}
    for thread, launches in requests.items():
        seq = sorted(by_thread[thread], key=lambda m: m.start)
        active, j = [], 0
        for a, b, i in sorted(launches):
            while j < len(seq) and seq[j].start <= a:
                active.append(seq[j])
                j += 1
            active = [m for m in active if m.end > a]
            containing = [m for m in active if m.end >= b]
            expected = "all_gather" if ops[i].kind == "AG" else "post_backward_reduce"
            scopes = [m for m in containing if m.kind == expected]
            if len(scopes) != 1 or not scopes[0].module:
                continue
            m = scopes[0]
            phase = "backward" if expected == "post_backward_reduce" else None
            prefetch = None
            if ops[i].kind == "AG":
                # The outer pre_* can refer to a different module than the prefetched one.
                outer = [
                    p
                    for p in containing
                    if p.module == m.module
                    and p.start <= m.start
                    and p.end >= m.end
                    and p.kind != expected
                ]
                dirs = {p.kind.split("_")[0] for p in outer if p.kind.endswith("_prefetch")}
                pre = {p.kind[4:] for p in outer if p.kind in ("pre_forward", "pre_backward")}
                if len(dirs) == 1:
                    phase = prefetch = next(iter(dirs))
                elif not dirs and len(pre) == 1:
                    phase = next(iter(pre))
            links[i] = dict(
                module=m.module,
                phase=phase,
                prefetch=prefetch,
                source="cann_connection_and_marker",
                connection_id=ops[i].connection,
            )
    return links


def verified_links(ops, links, mapping, rank, origin):
    """Validate a run-specific sidecar, preserving full, unclipped event keys."""
    if mapping is None:
        return
    if (
        not isinstance(mapping, dict)
        or type(mapping.get("rank")) is not int
        or rank is None
        or mapping["rank"] != rank
    ):
        raise ValueError("layer-map requires a matching rank")
    if type(mapping.get("origin_ns")) is not int or mapping["origin_ns"] != origin:
        raise ValueError("layer-map requires a matching origin_ns")
    items = mapping.get("events")
    if not isinstance(items, list) or not items:
        raise ValueError("layer-map needs nonempty events")
    index = defaultdict(list)
    for i, op in enumerate(ops):
        index[op.identity].append(i)
    seen = set()
    for item in items:
        if not isinstance(item, dict) or not all(
            isinstance(item.get(k), str) and item[k].strip()
            for k in ("group", "op", "module", "evidence")
        ):
            raise ValueError("Each layer-map event needs group, op, module and evidence")
        if not all(type(item.get(k)) is int for k in ("start_ns", "end_ns")):
            raise ValueError("Use integer ns in layer-map")
        key = tuple(item[k] for k in ("group", "op", "start_ns", "end_ns"))
        if len(index[key]) != 1 or key in seen:
            raise ValueError("Missing, duplicate or ambiguous layer-map event in selected window")
        seen.add(key)
        i = index[key][0]
        phase = item.get("phase")
        if (
            not ops[i].kind
            or phase not in ("forward", "backward", None)
            or (ops[i].kind == "RS" and phase == "forward")
        ):
            raise ValueError("Invalid layer-map operation or phase")
        old = links.get(i, {})
        if old and (
            old["module"] != item["module"] or (phase and old["phase"] and phase != old["phase"])
        ):
            raise ValueError("Conflicting layer-map and CANN evidence")
        row = dict(
            old,
            module=item["module"],
            phase=phase or old.get("phase"),
            evidence=item["evidence"],
            source="verified_map" if not old else "cann_and_map",
        )
        for field, kind in (("need_ns", "AG"), ("backward_compute_end_ns", "RS")):
            if field in item:
                if type(item[field]) is not int or item[field] < 0 or ops[i].kind != kind:
                    raise ValueError("Invalid layer-map device boundary")
                row[field] = item[field]
        links[i] = row


def split_exposure(ops, uncovered, start, end):
    """One bucket per device instance, with shared and unmatched segments separate."""
    edges = []
    for a, b in union(uncovered):
        if a < end and b > start:
            edges.extend(((max(a, start), 1, -1), (min(b, end), -1, -1)))
    for i, op in enumerate(ops):
        if op.start < end and op.end > start:
            edges.extend(((max(op.start, start), 1, i), (min(op.end, end), -1, i)))
    active = set()
    segments = defaultdict(list)
    inside, prev = False, start
    for t, delta, i in sorted(edges):
        if inside and t > prev:
            key = next(iter(active)) if len(active) == 1 else ("shared" if active else "unmatched")
            segments[key].append((prev, t))
        if i == -1:
            inside = delta == 1
        elif delta == 1:
            active.add(i)
        else:
            active.discard(i)
        prev = t
    return segments


def micro_exposure(segments, cycles, links, ops):
    """Slice exclusive exposure at marker boundaries. Never assign by launch time."""
    ends = [c[3] for c in cycles]
    rows = [
        dict(index=i, step=cycle[0], ag_ns=0, rs_ns=0, other_ns=0, shared_ns=0, unmatched_ns=0)
        for i, cycle in enumerate(cycles, 1)
    ]
    for key, intervals in segments.items():
        if key in links:
            column = ops[key].kind.lower() + "_ns"
        elif isinstance(key, str):
            column = key + "_ns"
        else:
            column = "other_ns"
        for a, b in intervals:
            j = bisect_right(ends, a)
            while j < len(rows) and cycles[j][1] < b:
                rows[j][column] += min(ends[j], b) - max(a, cycles[j][1])
                j += 1
    return rows


def analyze(db, markers, ops, tracks, start, end, origin, rank, mapping, cycles=()):
    links = automatic_links(db, ops, markers)
    verified_links(ops, links, mapping, rank, origin)
    segments = split_exposure(ops, tracks.get("COMM_NOT_OVERLAP_COMP", []), start, end)

    def duration(key):
        return sum(b - a for a, b in segments.get(key, ()))

    totals = dict(
        linked_ns=0,
        other_or_unlinked_ns=0,
        shared_ns=duration("shared"),
        unmatched_ns=duration("unmatched"),
    )
    events = []
    layers = defaultdict(list)
    for i, op in enumerate(ops):
        exposed = duration(i)
        totals["linked_ns" if i in links else "other_or_unlinked_ns"] += exposed
        if not op.kind:
            continue
        lo, hi = max(start, op.start), min(end, op.end)
        row = dict(
            group=op.group,
            op=op.name,
            kind=op.kind,
            start_ns=op.start,
            end_ns=op.end,
            in_window_ns=hi - lo,
            clipped=lo != op.start or hi != op.end,
            exclusive_ns=exposed,
            module=None,
            phase=None,
            source="unlinked",
        )
        if i in links:
            row.update(links[i])
            if "need_ns" in row and not row["clipped"] and start <= row["need_ns"] < end:
                row["ag_end_minus_need_ns"] = op.end - row["need_ns"]
            if "backward_compute_end_ns" in row and start <= row["backward_compute_end_ns"] < end:
                row["rs_exclusive_tail_ns"] = sum(
                    max(0, b - max(a, row["backward_compute_end_ns"]))
                    for a, b in segments.get(i, ())
                )
            layers[row["module"], op.kind, row["phase"], op.group].append(row)
        events.append(row)
    summaries = []
    for (module, kind, phase, group), rows in layers.items():
        summaries.append(
            dict(
                module=module,
                kind=kind,
                phase=phase,
                group=group,
                count=len(rows),
                exclusive_ns=sum(r["exclusive_ns"] for r in rows),
                clipped_count=sum(r["clipped"] for r in rows),
                prefetch_count=sum(bool(r.get("prefetch")) for r in rows),
            )
        )
    return dict(
        host_markers=host_summary(markers, start, end),
        events=events,
        layers=sorted(summaries, key=lambda r: -r["exclusive_ns"]),
        linked_events=len(links),
        exposure=totals,
        micro_exposure=micro_exposure(segments, cycles, links, ops),
    )
