"""FSDP2 host markers and conservative links to individual device collectives."""

import re
from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass

from . import exposure, prefetch
from .timeline import NS, Track
from .timeline import merge as union

# _with_fqn may append a mesh size. This is not a process group identifier.
_MARKER = re.compile(
    r"FSDP::(pre_forward|post_forward|pre_backward|post_backward_reshard|"
    r"post_backward_reduce|post_backward_rs_wait|post_backward_accumulate|"
    r"root_pre_forward|root_post_backward_callback|inputs_to_device|cast_forward_inputs|"
    r"all_gather|all_gather_copy_out)"
    r"(?: \((.+)\))?(?: \[pg=(\d+)\])?"
)
_PREFETCH = re.compile(r"FSDP::(forward|backward)_prefetch for (.*)")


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


def match_launches(ops, markers, launches, copy_times, steps, start, end):
    """Use evidence from both runtime paths, rejecting conflicts."""
    by_thread = defaultdict(list)
    for m in markers:
        if m.thread is not None and m.end > m.start:
            by_thread[m.thread].append(m)
    requests = defaultdict(list)
    for i, calls in launches.items():
        if ops[i].kind:
            for call in calls:
                requests[call.thread].append((call.start, i, call))
    candidates = defaultdict(list)
    ambiguous = set()
    by_scope = defaultdict(set)
    copies = prefetch.pair_copies(markers, steps)
    for thread, calls in requests.items():
        seq = sorted(by_thread[thread], key=lambda m: m.start)
        active, j = [], 0
        for a, i, call in sorted(calls, key=lambda v: v[0]):
            while j < len(seq) and seq[j].start <= a:
                active.append(seq[j])
                j += 1
            active = [m for m in active if m.end > a]
            expected = "all_gather" if ops[i].kind == "AG" else "post_backward_reduce"
            scopes = [m for m in active if m.kind == expected and m.end >= call.end]
            if len(scopes) > 1:
                ambiguous.add(i)
            if len(scopes) != 1:
                continue
            m = scopes[0]
            by_scope[m].add(i)
            phase = "backward" if ops[i].kind == "RS" else None
            direction = None
            trigger = "post_backward_reduce" if ops[i].kind == "RS" else "all_gather"
            if ops[i].kind == "AG":
                outer = [
                    p
                    for p in active
                    if p.module == m.module and p.start <= m.start and p.end >= m.end
                ]
                dirs = [p.kind.split("_")[0] for p in outer if p.kind.endswith("_prefetch")]
                pre = {p.kind[4:] for p in outer if p.kind in ("pre_forward", "pre_backward")}
                if len(dirs) == 1:
                    phase = direction = dirs[0]
                    trigger = direction + "_prefetch"
                elif not dirs and len(pre) == 1:
                    phase = next(iter(pre))
                    trigger = "pre_" + phase
            row = dict(
                module=m.module or None,
                phase=phase,
                prefetch=direction,
                source=call.source,
                connection_id=ops[i].connection,
                host_index=call.host_index,
                host_start_ns=call.start,
                host_end_ns=call.end,
                scope_start_ns=m.start,
                scope_end_ns=m.end,
                scope_confirmed=True,
                trigger=trigger,
                parents=list(call.parents),
            )
            if m in copies and start <= call.start and copies[m].end <= end and ops[i].end <= end:
                copy = copies[m]
                row["host_lead_ns"] = copy.start - call.start
                row["copy_scope_start_ns"] = copy.start
                task = copy_times.get(copy)
                if task is not None and ops[i].end <= task < end:
                    row["copy_task_start_ns"] = task
                    row["copy_gap_ns"] = task - ops[i].end
            candidates[i].append((m, row))
    links = {}
    for i, choices in candidates.items():
        keys = {(m, r["phase"], r["prefetch"]) for m, r in choices}
        if i not in ambiguous and len(keys) == 1:
            m, row = choices[0]
            if len(by_scope[m]) > 1:
                # A scope can issue multiple AGs. Its module remains known,
                # but a single copy-out cannot be attached to any one AG.
                for field in (
                    "host_lead_ns",
                    "copy_scope_start_ns",
                    "copy_task_start_ns",
                    "copy_gap_ns",
                ):
                    row.pop(field, None)
            links[i] = row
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
            (old.get("module") and old["module"] != item["module"])
            or (phase and old["phase"] and phase != old["phase"])
        ):
            raise ValueError("Conflicting layer-map and dispatch evidence")
        row = dict(
            old,
            module=item["module"],
            phase=phase or old.get("phase"),
            evidence=item["evidence"],
            source="verified_map" if not old else "dispatch_and_map",
        )
        for field, kind in (("need_ns", "AG"), ("backward_compute_end_ns", "RS")):
            if field in item:
                if type(item[field]) is not int or item[field] < 0 or ops[i].kind != kind:
                    raise ValueError("Invalid layer-map device boundary")
                row[field] = item[field]
        links[i] = row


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


def order_calls(events, cycles):
    """Label repeated submissions by micro-step, FSDP direction and host phase.

    Use the host submission for order only. Device time is still clipped by
    interval intersection. A repeated FQN does not establish parameter identity.
    """
    starts = [r[1] for r in cycles]
    by_key = defaultdict(list)
    for j, r in enumerate(events):
        if not r.get("scope_confirmed"):
            continue
        t = r["host_start_ns"]
        i = bisect_right(starts, t) - 1
        if i < 0 or r["host_end_ns"] > cycles[i][3]:
            continue
        _, _, b, _ = cycles[i]
        if t < b < r["host_end_ns"]:
            continue
        r["host_micro"] = i + 1
        r["host_phase"] = "forward" if t < b else "backward"
        if not r["module"] or not r.get("phase") or r["clipped"]:
            continue
        key = (i, r["host_phase"], r["phase"], r["module"], r["group"], r["kind"])
        by_key[key].append(j)
    repeated = []
    for indices in by_key.values():
        if len(indices) < 2:
            continue
        indices.sort(key=lambda j: events[j]["host_start_ns"])
        rows = [events[j] for j in indices]
        if any(x["scope_end_ns"] > y["scope_start_ns"] for x, y in zip(rows, rows[1:])):
            continue
        repeated.append(indices)
        for i, r in enumerate(rows, 1):
            r["call_index"] = i
            r["calls_in_series"] = len(rows)
    return repeated


def evidence(host, candidates, named, scopes=0):
    """Describe support for attribution, without inferring the project's actual backend."""
    if named:
        level = "module_links"
    elif scopes:
        level = "scope_only"
    else:
        level = "host_only" if host else "unconfirmed"
    return dict(level=level, candidates=candidates, named=named, without_module=candidates - named,
                scope_only=scopes, supported_host_calls=sum(m["count"] for m in host),
                note="仅评估当前窗口的关联证据。实际并行后端、需求点和预取收益需独立核实")


def analyze(
    markers,
    ops,
    tracks,
    start,
    end,
    origin,
    rank,
    mapping,
    *,
    cycles,
    steps,
    launches,
    copy_times,
    segments,
    partners,
):
    """Analyze normalized records only. Unknown links preserve their original time."""
    links = match_launches(ops, markers, launches, copy_times, steps, start, end)
    verified_links(ops, links, mapping, rank, origin)
    named = {i for i, r in links.items() if r["module"]}
    compute = Track(tracks.get("COMPUTE", []))
    uncovered = Track(tracks.get("COMM_NOT_OVERLAP_COMP", []))
    shared = Track(segments.get("shared", ()))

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
        totals["linked_ns" if i in named else "other_or_unlinked_ns"] += exposed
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
            prefetch.measure(row, compute, uncovered, lo, hi)
            if row.get("prefetch") and row["module"] and not row["clipped"]:
                row["timeline"] = prefetch.timeline(row, compute, shared, segments.get(i, ()))
                row["relative_start_ns"] = op.start - origin
                kind, width = row["timeline"][-1]
                row["exclusive_tail_ns"] = width if kind == "exclusive" else 0
            if op.kind == "AG":
                row["shared_with"] = exposure.peers(partners[i])
                if sum(r["shared_ns"] for r in row["shared_with"]) != row["shared_exposed_ns"]:
                    raise ValueError("Shared exposure breakdown mismatch")
            if row["module"]:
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
                in_window_ns=sum(r["in_window_ns"] for r in rows),
                compute_overlap_ns=sum(r["compute_overlap_ns"] for r in rows),
                shared_exposed_ns=sum(r["shared_exposed_ns"] for r in rows),
                exclusive_ns=sum(r["exclusive_ns"] for r in rows),
                clipped_count=sum(r["clipped"] for r in rows),
                prefetch_count=sum(bool(r.get("prefetch")) for r in rows),
            )
        )
    host = host_summary(markers, start, end)
    return dict(
        host_markers=host,
        evidence=evidence(host, len(events), len(named), len(links) - len(named)),
        events=events,
        layers=sorted(summaries, key=lambda r: -r["exclusive_ns"]),
        repeated_calls=order_calls(events, cycles),
        linked_events=len(named),
        unnamed_scope_events=len(links) - len(named),
        prefetch_summary=prefetch.summarize(events, markers, start, end),
        exposure=totals,
        micro_exposure=micro_exposure(segments, cycles, named, ops),
    )
