"""Recover first framework tensor signatures only along unambiguous dispatch chains."""

import re
from bisect import bisect_right
from collections import Counter, defaultdict

from .ascend_links import columns
from .timeline import NS

_MAX_TASKS = 40_000
_MAX_CALLS = 200_000


def _field(value):
    if isinstance(value, str):
        first = value.split(";", 1)[0].strip()
        if first.lower() not in ("", "na", "n/a", "none", "null", "unknown", "-"):
            return first
    return None


def _family(label):
    return label.replace("_", "").lower()


def _candidates(names, workload):
    ids = defaultdict(list)
    aten = defaultdict(set)
    for key, value in names.items():
        if type(key) is not int or not isinstance(value, str):
            continue
        if value.startswith(("aclnn", "aten::", "Enqueue@", "Dequeue@")):
            ids[value].append(key)
        if value.startswith("aten::"):
            aten[_family(value[6:].split(".", 1)[0])].add(value)
    targets, labels = {}, {}
    remaining = _MAX_TASKS
    for op in workload.get("operators", [])[:32]:
        name = op["name"]
        if _field(op.get("shape")) and _field(op.get("dtype")):
            continue
        head = name.split("_", 1)[0]
        if not re.fullmatch(r"aclnn[A-Z][A-Za-z0-9]*", head) or name not in ids:
            continue
        family = _family(head[5:])
        eq, dq = "Enqueue@" + head, "Dequeue@" + head
        count = op.get("count", 0)
        if not aten[family] or eq not in ids or dq not in ids or count > min(25000, remaining):
            continue
        remaining -= count
        for key in ids[name]:
            targets[key] = (op, family)
        for label in (eq, dq, *aten[family]):
            for key in ids[label]:
                labels[key] = (family, label)
    return targets, labels


def _outer_index(groups):
    """Index all possible same-thread parents, including long nested scopes."""
    indexes = {}
    for key, rows in groups.items():
        rows.sort(key=lambda r: r[0])
        starts, ends = [], []
        for row in rows:
            starts.append(row[0])
            ends.append(max(row[1], ends[-1]) if ends else row[1])
        indexes[key] = rows, starts, ends

    def find(family, tid, a, b):
        entry = indexes.get((family, tid))
        if not entry:
            return None
        rows, starts, ends = entry
        j = bisect_right(starts, a) - 1
        match = None
        while j >= 0 and ends[j] >= b:
            if rows[j][1] >= b:
                if match is not None:
                    return None
                match = rows[j]
            j -= 1
        return match

    return find


def _framework(db, labels, lo, hi):
    q = ",".join(map(str, labels))
    sql = f"""SELECT CAST(startNs AS INTEGER),CAST(endNs AS INTEGER),globalTid,
                     connectionId,name,inputShapes,inputDtypes
              FROM PYTORCH_API WHERE name IN ({q})
              AND CAST(startNs AS INTEGER) >= ? AND CAST(startNs AS INTEGER) < ?"""
    scopes, dequeue = defaultdict(list), defaultdict(list)
    enqueue, indices = [], set()
    for i, row in enumerate(db.execute(sql, (lo, hi))):
        if i >= _MAX_CALLS:
            return None
        a, b, tid, idx, key, _, _ = row
        family, label = labels[key]
        if b is None or a >= b or type(tid) is not int or tid <= 0:
            continue
        if label.startswith("aten::"):
            scopes[family, tid].append(row)
        elif type(idx) is int and idx >= 0:
            indices.add(idx)
            if label.startswith("Enqueue@"):
                enqueue.append(row)
            else:
                dequeue[family, tid].append(row)
    if not enqueue or not scopes or not dequeue:
        return None
    ids = ",".join(map(str, indices))
    edges = {}
    for idx, cid in db.execute(f"SELECT id,connectionId FROM CONNECTION_IDS WHERE id IN ({ids})"):
        if idx in edges or type(cid) is not int or cid < 0:
            edges[idx] = None
        else:
            edges[idx] = cid
    unique = {}
    for row in enqueue:
        cid = edges.get(row[3])
        if cid is not None:
            unique[cid] = None if cid in unique else row
    dq_count = Counter(edges.get(r[3]) for rs in dequeue.values() for r in rs)
    return _outer_index(scopes), _outer_index(dequeue), edges, unique, dq_count


def _tasks(db, targets, lo, hi):
    filters, args = "", [lo, hi]
    if "deviceId" in columns(db, "TASK"):
        table = "OVERLAP_ANALYSIS" if "deviceId" in columns(db, "OVERLAP_ANALYSIS") else "TASK"
        device = db.execute(f"SELECT deviceId FROM {table} LIMIT 1").fetchone()
        if not device or device[0] is None:
            return {}
        if table == "TASK" and db.execute(
            "SELECT 1 FROM TASK WHERE deviceId != ? LIMIT 1", device
        ).fetchone():
            return {}
        filters = "AND t.deviceId=?"
        args.append(device[0])
    ids = ",".join(map(str, targets))
    sql = f"""SELECT i.name,t.globalTaskId,t.connectionId,CAST(t.startNs AS INTEGER),
                     CAST(t.endNs AS INTEGER),CAST(c.startNs AS INTEGER),
                     CAST(c.endNs AS INTEGER),c.globalTid,c.name
              FROM TASK t JOIN COMPUTE_TASK_INFO i ON t.globalTaskId=i.globalTaskId
              JOIN CANN_API c ON t.connectionId=c.connectionId
              WHERE i.name IN ({ids}) AND CAST(t.startNs AS INTEGER)>=?
                    AND CAST(t.startNs AS INTEGER)<? {filters}"""
    tasks, duplicate, gids = {}, set(), set()
    for i, row in enumerate(db.execute(sql, args)):
        if i >= _MAX_TASKS:
            return {}
        gid, cid = row[1:3]
        if type(cid) is not int or cid < 0 or gid is None:
            continue
        if gid in gids:
            duplicate.add(gid)
        gids.add(gid)
        tasks[cid] = None if cid in tasks else row
    return [r for r in tasks.values() if r and r[1] not in duplicate]


def enrich(db, names, lo, hi, workload):
    """Attach per-signature device durations, preserving the device metadata."""
    if db is None or not workload.get("operators"):
        return
    required = {
        "TASK": {"globalTaskId", "startNs", "endNs", "connectionId"},
        "COMPUTE_TASK_INFO": {"globalTaskId", "name"},
        "PYTORCH_API": {"name", "globalTid", "startNs", "endNs", "connectionId",
                        "inputShapes", "inputDtypes"},
        "CANN_API": {"name", "globalTid", "startNs", "endNs", "connectionId"},
        "CONNECTION_IDS": {"id", "connectionId"},
    }
    if any(not fields <= columns(db, t) for t, fields in required.items()):
        return
    targets, labels = _candidates(names, workload)
    if not targets:
        return
    chain = _framework(db, labels, lo, hi)
    if not chain:
        return
    scope, dequeue, edges, enqueue, counts = chain
    groups = defaultdict(lambda: defaultdict(lambda: [0, 0]))
    for key, _, _, a, b, start, end, tid, launch in _tasks(db, targets, lo, hi):
        label = names.get(launch)
        if (not isinstance(label, str) or not (label == "launch" or label.startswith("aclrtLaunchKernel"))
                or None in (b, start, end) or not (start < end and start <= a < b)):
            continue
        op, family = targets[key]
        dq = dequeue(family, tid, start, end)
        cid = edges.get(dq[3]) if dq else None
        eq = enqueue.get(cid)
        if not eq or counts[cid] != 1 or labels[eq[4]][0] != family or eq[0] > dq[0]:
            continue
        call = scope(family, eq[2], eq[0], eq[1])
        if not call:
            continue
        shape, dtype = (_field(names.get(k, k)) for k in call[5:7])
        if not shape or not dtype:
            continue
        group = groups[op["name"]][labels[call[4]][1], shape, dtype]
        group[0] += 1
        group[1] += min(b, hi) - a
    for op in workload["operators"]:
        rows = groups.get(op["name"])
        if rows:
            op["framework_signatures"] = [
                dict(api=api, shape=shape, dtype=dtype, count=n, sum_s=t / NS, mean_ms=t / n / 1e6)
                for (api, shape, dtype), (n, t) in sorted(rows.items(), key=lambda x: -x[1][1])
            ]
