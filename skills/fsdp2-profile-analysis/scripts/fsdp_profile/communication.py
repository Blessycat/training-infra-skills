"""Tail statistics, framework context and task counter quality for Ascend collectives."""

import math
from array import array
from bisect import bisect_left
from collections import Counter, defaultdict
from statistics import median

from . import ascend_links
from .ascend_links import columns
from .fsdp import Op
from .timeline import NS, Track, merge


def _enum(db, table):
    if not {"id", "name"} <= columns(db, table):
        return {}
    return dict(db.execute(f'SELECT id,name FROM "{table}"'))


def _optional(fields, *names):
    return ", ".join(f'"{name}"' if name in fields else "NULL" for name in names)


def _integer(value):
    if isinstance(value, float) and not value.is_integer():
        return None
    try:
        return int(value)
    except (ValueError, TypeError, OverflowError):
        return None


def _positive(value):
    try:
        n = float(value)
        return n if math.isfinite(n) and n > 0 else None
    except (ValueError, TypeError, OverflowError):
        return None


def _p95(values):
    return values[(95 * len(values) - 1) // 100] if values else None


def _bandwidth(db, lo, hi, op_ids):
    """Report raw counters by transport, never infer a physical utilization rate."""
    fields = columns(db, "COMMUNICATION_TASK_INFO")
    result = dict(
        tasks=0, valid=0, positive_size=0, positive_bandwidth=0, by_transport=[],
        status="unavailable", median_raw=None, p95_raw=None,
        note="仅按传输类型统计同一任务中大小和带宽均为正且有限的导出原值。缺少链路峰值口径，不能换算为物理带宽利用率。",
    )
    by_id = "opId" in fields and op_ids is not None
    if not by_id and "timestampNs" not in fields:
        return result
    types = _enum(db, "ENUM_HCCL_TRANSPORT_TYPE")
    counters = defaultdict(Counter)
    samples = defaultdict(lambda: array("d"))
    keys = _optional(fields, "opId", "timestampNs", "transportType", "size", "bandwidth")
    for oid, ts, transport, size, bw in db.execute(f"SELECT {keys} FROM COMMUNICATION_TASK_INFO"):
        if by_id and oid not in op_ids:
            continue
        if ts is not None:
            time = _integer(ts)
            if time is None or not lo <= time < hi:
                continue
        elif not by_id or not op_ids[oid]:
            # Without a timestamp we cannot place a crossing op's tasks in this window.
            continue
        label = types.get(transport, transport)
        tag = str(label).strip() if label is not None else "未记录"
        unavailable = tag.upper().replace("/", "") in {"NA", "UNKNOWN", "INVALID", "NONE", ""}
        speed = _positive(bw)
        has_size = _positive(size) is not None
        row = counters[tag]
        row["tasks"] += 1
        row["positive_size"] += has_size
        row["positive_bandwidth"] += speed is not None
        if has_size and speed is not None and not unavailable:
            samples[tag].append(speed)
    for tag, row in sorted(counters.items()):
        values = sorted(samples.pop(tag, ()))
        entry = dict(
            transport=tag, valid=len(values), median_raw=median(values) if values else None,
            p95_raw=_p95(values), **row,
        )
        result["by_transport"].append(entry)
        for field in ("tasks", "valid", "positive_size", "positive_bandwidth"):
            result[field] += entry[field]
    if result["tasks"]:
        result["status"] = "available" if result["valid"] else "no_valid_samples"
    valid = [r for r in result["by_transport"] if r["valid"]]
    if len(valid) == 1:
        for key in ("median_raw", "p95_raw"):
            result[key] = valid[0][key]
    return result


_CONTEXT = {
    "gradient": "AccumulateGrad 内的 AllReduce",
    "fsdp": "FSDP 通信作用域",
    "checkpoint": "CheckpointFunction 范围",
    "checkpoint_backward": "CheckpointFunctionBackward 范围",
    "optimizer": "优化器调用范围",
    "framework": "框架调用范围",
    "unknown": "未确认",
}


def _kind(op, parents):
    if ascend_links._family(op.name) == "allreduce" and any(
        p.endswith("::AccumulateGrad") for p in parents
    ) and any(
        p.startswith(("c10d::", "_c10d_functional::"))
        and "allreduce" in p.lower().replace("_", "") for p in parents
    ):
        return "gradient"
    fsdp = {"AG": "FSDP::all_gather", "RS": "FSDP::post_backward_reduce"}.get(op.kind)
    if fsdp and sum(p.split(" ")[0] == fsdp for p in parents) == 1:
        return "fsdp"
    if any(p.endswith("CheckpointFunctionBackward") for p in parents):
        return "checkpoint_backward"
    if "CheckpointFunction" in parents:
        return "checkpoint"
    if any(p.startswith("Optimizer.step") for p in parents):
        return "optimizer"
    return "framework" if parents else "unknown"


def _contexts(db, ops, names, launches):
    """Reuse verified framework dispatches. Require containment on the submitter's TID."""
    requests = defaultdict(list)
    for i, calls in launches.items():
        for c in calls:
            if c.source == "pytorch_connection_and_marker":
                requests[c.thread].append((c.start, c.end, i))
    if not requests:
        return {}
    frames = {}
    for key, name in names.items():
        if type(key) is not int or not isinstance(name, str):
            continue
        if name.startswith(("c10d::", "_c10d_functional::", "Optimizer.step",
                            "FSDP::all_gather", "FSDP::post_backward_reduce")) or (
            name.startswith(("autograd::engine::evaluate_function:", "torch::autograd::",
                             "CheckpointFunction"))
            and name.endswith(("::AccumulateGrad", "CheckpointFunction", "CheckpointFunctionBackward"))
        ):
            frames[key] = "scope"
        elif name.lower().split("::")[-1].startswith(("npu_moe_init_routing", "moe_init_routing")):
            frames[key] = "routing"
    if not frames:
        return {}
    ids = ",".join(map(str, frames))
    scopes, routes = defaultdict(list), defaultdict(list)
    query = f"SELECT startNs,endNs,globalTid,name FROM PYTORCH_API WHERE name IN ({ids})"
    for a, b, t, key in db.execute(query):
        if t not in requests or a is None or b is None or int(a) >= int(b):
            continue
        if frames[key] == "routing":
            routes[t].append((int(a), int(b), names[key]))
        else:
            scopes[t].append((int(a), -int(b), names[key]))
    result = {}
    for tid, calls in requests.items():
        seq = sorted(scopes[tid])
        routing = sorted(routes[tid])
        pos, active = 0, []
        for a, b, i in sorted(calls):
            while pos < len(seq) and seq[pos][0] <= a:
                active.append(seq[pos])
                pos += 1
            active = [r for r in active if -r[1] > a]
            enclosing = [r for r in active if -r[1] >= b]
            if any(y[1] < x[1] for x, y in zip(enclosing, enclosing[1:])):
                continue
            parents = [r[2] for r in enclosing]
            kind = _kind(ops[i], parents)
            prior = None
            if ops[i].kind == "AG" and kind in ("checkpoint", "checkpoint_backward"):
                # A unique preceding routing API is a clue, not a tensor dependency.
                left = max(r[0] for r in enclosing if r[2].endswith(
                    ("CheckpointFunction", "CheckpointFunctionBackward")
                ))
                j = bisect_left(routing, (left,))
                if j + 1 == bisect_left(routing, (a,)) and routing[j][1] <= a:
                    prior = routing[j][2]
            result[i] = kind, parents, prior
    return result


def _exposure(ops, lo, hi, track, stages):
    """Charge solo time only to a single instance, even within the same bucket."""
    edges = []
    for i, op in enumerate(ops):
        edges.extend(((max(lo, op.start), 1, i), (min(hi, op.end), -1, i)))
    only = [0] * len(ops)
    parts = [Counter() for _ in ops]
    stage = 0
    live = set()
    prev = lo
    for t, action, i in sorted(edges):
        if t > prev and len(live) == 1:
            index = next(iter(live))
            only[index] += track.length(prev, t)
            while stage < len(stages) and stages[stage]["end_ns"] <= prev:
                stage += 1
            j = stage
            while j < len(stages) and stages[j]["start_ns"] < t:
                seg = stages[j]
                parts[index][seg["kind"]] += track.length(
                    max(prev, seg["start_ns"]), min(t, seg["end_ns"]))
                j += 1
        if action > 0:
            live.add(i)
        else:
            live.remove(i)
        prev = t
    return only, parts


def collect(db, names, lo, hi, uncovered, *, launches=None, stages=()):
    """Only complete instances enter duration quantiles. Bucket unions can overlap.

    launches optionally reuses ascend_links.collect for the identical window.
    """
    fields = columns(db, "COMMUNICATION_OP")
    if not {"startNs", "endNs", "groupName", "opName"} <= fields:
        return dict(buckets=[], bandwidth=_bandwidth(db, lo, hi, None))
    types = _enum(db, "ENUM_HCCL_DATA_TYPE")
    extra = _optional(fields, "connectionId", "opId", "count", "dataType", "deviceId")
    query = f"SELECT startNs,endNs,groupName,opName,{extra} FROM COMMUNICATION_OP"
    records, seen, devices = [], Counter(), set()
    for a, b, g, n, cid, oid, count, dtype, device in db.execute(query):
        a, b = int(a), int(b)
        if oid is not None:
            seen[oid] += 1
        if a >= b or a >= hi or b <= lo:
            continue
        if device is not None:
            devices.add(str(device))
        op = Op(a, b, names.get(g, str(g)), names.get(n, str(n)), cid)
        elements = _integer(count)
        dt = types.get(dtype, str(dtype) if dtype is not None else None)
        records.append((op, oid, elements if elements is not None and elements >= 0 else None, dt))
    if len(devices) > 1:
        raise ValueError("Cannot combine communication evidence from multiple devices")
    # Reuse the same index order as ascend_links.operations, including stable ties.
    records.sort(key=lambda r: (r[0].start, r[0].end, r[0].group, r[0].name))
    ops = [r[0] for r in records]
    ids = {oid: lo <= op.start and op.end <= hi for op, oid, _, _ in records if seen[oid] == 1}
    bandwidth = _bandwidth(db, lo, hi, ids if "opId" in fields else None)
    if launches is None:
        launches = ascend_links.collect(db, ops, names, next(iter(devices), None), ())[0]
    contexts = _contexts(db, ops, names, launches)
    track = Track(uncovered)
    only, parts = _exposure(ops, lo, hi, track, stages)
    groups = defaultdict(list)
    for i, (op, _, elements, dtype) in enumerate(records):
        kind = contexts.get(i, ("unknown",))[0]
        groups[op.group, op.name.split("__")[0], elements, dtype, kind].append(i)
    buckets = []
    for (group, name, elements, dtype, kind), indices in groups.items():
        complete = [i for i in indices if lo <= ops[i].start and ops[i].end <= hi]
        times = sorted((ops[i].end - ops[i].start) / 1e6 for i in complete)
        tail = [v for v in times if v >= 100]
        totals = Counter()
        for j in indices:
            totals.update(parts[j])
        spans = merge((max(lo, ops[i].start), min(hi, ops[i].end)) for i in indices)
        i = max(complete or indices, key=lambda j: min(hi, ops[j].end) - max(lo, ops[j].start))
        op = ops[i]
        _, parents, prior = contexts.get(i, ("unknown", [], None))
        example = dict(
            name=op.name, connection_id=op.connection, start_ns=op.start, end_ns=op.end,
            duration_ms=(op.end - op.start) / 1e6, clipped=not bool(complete),
            only_s=only[i] / NS,
            uncovered_s=track.length(max(lo, op.start), min(hi, op.end)) / NS,
            parents=parents, route_prior=prior,
        )
        buckets.append(dict(
            group=group, op=name, elements=elements, dtype=dtype,
            context_kind=kind, context=_CONTEXT[kind], count=len(indices),
            complete_count=len(times), median_ms=median(times) if times else None,
            p95_ms=_p95(times), max_ms=times[-1] if times else None,
            over_100ms_count=len(tail), over_100ms_s=sum(tail) / 1000,
            route_prior_count=sum(bool(contexts[j][2]) for j in indices if j in contexts),
            phase_only_s={k: v / NS for k, v in totals.items()},
            only_s=sum(only[j] for j in indices) / NS,
            uncovered_s=sum(track.length(a, b) for a, b in spans) / NS,
            example=example,
        ))
    buckets.sort(key=lambda r: (-r["uncovered_s"], -r["only_s"]))
    return dict(buckets=buckets, bandwidth=bandwidth)
