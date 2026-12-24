"""Ascend-specific joins. No ownership decisions are made from nearby timestamps."""

from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from typing import Optional

from .fsdp import Op


def columns(db, table):
    return {r[1] for r in db.execute(f'PRAGMA table_info("{table}")')}


@dataclass(frozen=True)
class Dispatch:
    start: int
    end: int
    thread: int
    source: str
    host_index: Optional[int] = None
    parents: tuple = ()


def _family(name):
    return name.lower().split("__")[0].replace("_", "").removeprefix("hccl").removeprefix("hcom")


def _valid_tid(t):
    return type(t) is int and t > 0


def _direct(db, candidates):
    if not {"startNs", "endNs", "globalTid", "connectionId"} <= columns(db, "CANN_API"):
        return {}
    result = {}
    for a, b, tid, cid in db.execute("SELECT startNs,endNs,globalTid,connectionId FROM CANN_API"):
        if cid in candidates:
            if cid in result or not _valid_tid(tid) or a is None or b is None or int(a) >= int(b):
                result[cid] = None
            else:
                result[cid] = Dispatch(int(a), int(b), tid, "cann_connection_and_marker")
    return result


def collect(db, ops, names, device, copy_scopes):
    """Find the HCCL submission even when CANN runs on a separate queue thread.

    The framework index is NOT the CANN connection ID. Permit multiple edges
    (e.g. scheduler plus collective) only if exactly one reaches a collective.
    Never collapse ambiguity by picking the earliest or nearest record.
    """
    candidates = {op.connection for op in ops if type(op.connection) is int and op.connection > 0}
    if not candidates or "connectionId" not in columns(db, "COMMUNICATION_OP"):
        return {}, {}, {}
    counts = Counter()
    for (cid,) in db.execute("SELECT connectionId FROM COMMUNICATION_OP"):
        counts[cid] += 1
    unique = {cid for cid in candidates if counts[cid] == 1}
    direct = _direct(db, unique)
    can_join = {"startNs", "endNs", "globalTid", "connectionId", "name"} <= columns(
        db, "PYTORCH_API"
    ) and {"id", "connectionId"} <= columns(db, "CONNECTION_IDS")
    host = defaultdict(list)
    connections = defaultdict(set)
    comm_per_index = Counter()
    copy_calls = []
    parents = defaultdict(list)
    if can_join:
        repeated = {
            idx
            for (idx,) in db.execute(
                "SELECT connectionId FROM PYTORCH_API WHERE connectionId IS NOT NULL "
                "GROUP BY connectionId HAVING COUNT(*) > 1"
            )
        }
        # Restrict the host scan to names relevant to dispatch and nesting.
        keys = [
            i
            for i, n in names.items()
            if type(i) is int
            and isinstance(n, str)
            and (
                n.lower().startswith("hccl")
                or n == "aclnnInplaceCopy"
                or n.startswith(("_", "CheckpointFunction", "autograd::engine::evaluate_function:"))
            )
        ]
        if keys:
            ids = ",".join(str(i) for i in keys)
            query = f"SELECT startNs,endNs,globalTid,connectionId,name FROM PYTORCH_API WHERE name IN ({ids})"
            for a, b, t, idx, n in db.execute(query):
                if a is None or b is None:
                    continue
                a, b = int(a), int(b)
                name = names[n]
                if name.lower().startswith("hccl") and idx is not None:
                    host[idx].append(
                        (name, Dispatch(a, b, t, "pytorch_connection_and_marker", idx))
                    )
                elif name == "aclnnInplaceCopy" and copy_scopes and _valid_tid(t):
                    copy_calls.append((a, b, t, idx))
                elif (
                    _valid_tid(t)
                    and b > a
                    and (
                        name.startswith(("_", "CheckpointFunction"))
                        or name.startswith("autograd::engine::evaluate_function:")
                    )
                ):
                    parents[t].append((a, b, name))
        # An index belongs to one framework row. A task edge shared by
        # multiple indices cannot establish which scope submitted the copy.
        copy_indexes = {
            idx
            for _, _, _, idx in copy_calls
            if type(idx) is int and idx >= 0 and idx not in repeated
        }
        repeated_edges = (
            {
                cid
                for (cid,) in db.execute(
                    "SELECT connectionId FROM CONNECTION_IDS GROUP BY connectionId HAVING COUNT(*) > 1"
                )
            }
            if copy_indexes
            else set()
        )
        copy_ids = defaultdict(set)
        for idx, cid in db.execute("SELECT id,connectionId FROM CONNECTION_IDS"):
            if type(cid) is int and cid > 0 and cid in counts:
                connections[cid].add(idx)
                comm_per_index[idx] += 1
            if idx in copy_indexes and type(cid) is int and cid > 0 and cid not in repeated_edges:
                copy_ids[cid].add(idx)

    launches = {}
    context = {}
    for i, op in enumerate(ops):
        cid = op.connection
        if cid not in unique:
            continue
        sources = []
        if connections[cid]:
            if len(connections[cid]) != 1:
                continue
            idx = next(iter(connections[cid]))
            if (
                type(idx) is not int
                or idx < 0
                or idx in repeated
                or comm_per_index[idx] != 1
                or len(host[idx]) > 1
            ):
                continue
            if host[idx]:
                name, call = host[idx][0]
                if (
                    _family(name) != _family(op.name)
                    or not _valid_tid(call.thread)
                    or not call.start < call.end
                    or call.start > op.start
                ):
                    continue
                if op.kind or _family(name) == "alltoallv":
                    call = replace(call, parents=_context(parents[call.thread], call))
                sources.append(call)
                if _family(name) == "alltoallv":
                    context[i] = call.parents
        if direct.get(cid) and direct[cid].start <= op.start:
            sources.append(direct[cid])
        if sources:
            launches[i] = sources
    copies = (
        _device_copies(db, names, device, copy_scopes, copy_calls, copy_ids) if copy_calls else {}
    )
    return launches, copies, context


def _context(parents, call):
    """Retain explicit call-chain observations, without assigning a business role."""
    enclosing = sorted(((a, -b, n) for a, b, n in parents if a <= call.start and b >= call.end))
    chain = [n for _, _, n in enclosing]
    if any(y[1] < x[1] for x, y in zip(enclosing, enclosing[1:])):
        return ()
    return tuple(chain)


def _device_copies(db, names, device, scopes, calls, edges):
    """First observed copy task for a completely traced copy-out scope.

    Only support the explicit aclnnInplaceCopy path. Missing or non-unique
    edges disable this metric without invalidating collective attribution.
    """
    if (
        not edges
        or not {"startNs", "endNs", "deviceId", "connectionId", "globalTaskId"}
        <= columns(db, "TASK")
        or not {"name", "globalTaskId"} <= columns(db, "COMPUTE_TASK_INFO")
    ):
        return {}
    duplicate_tasks = {
        gid
        for (gid,) in db.execute(
            "SELECT globalTaskId FROM TASK WHERE deviceId=? GROUP BY globalTaskId HAVING COUNT(*)>1",
            (device,),
        )
    }
    task_names = {}
    for gid, n in db.execute("SELECT globalTaskId,name FROM COMPUTE_TASK_INFO"):
        task_names[gid] = names.get(n, "") if gid not in task_names else ""
    starts = {}
    for cid, dev, gid, a, b in db.execute(
        "SELECT connectionId,deviceId,globalTaskId,startNs,endNs FROM TASK"
    ):
        if cid not in edges or len(edges[cid]) != 1 or str(dev) != str(device):
            continue
        if (
            gid is None
            or gid in duplicate_tasks
            or a is None
            or b is None
            or not (task_names.get(gid) or "").startswith("aclnnInplaceCopy")
            or int(b) <= int(a)
        ):
            continue
        idx = next(iter(edges[cid]))
        starts[idx] = min(int(a), starts.get(idx, int(a)))
    per_thread = defaultdict(list)
    for m in scopes:
        per_thread[m.thread].append(m)
    seen = Counter(idx for a, b, t, idx in calls)
    hits = defaultdict(list)
    invalid = set()
    for a, b, t, idx in calls:
        matches = [m for m in per_thread[t] if m.start <= a and m.end >= b]
        if (
            len(matches) != 1
            or idx is None
            or seen[idx] != 1
            or idx not in starts
            or starts[idx] < a
            or a >= b
        ):
            invalid.update(matches)
        else:
            hits[matches[0]].append(starts[idx])
    return {m: min(times) for m, times in hits.items() if m not in invalid}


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
