"""集合通信序列核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import plain_data


def read_object(path):
    data = plain_data.read(path)
    if not isinstance(data, dict):
        raise ValueError("需要 Flight Recorder 对象")
    return data


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数")
    return value


def label(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{field} 需要非空标识")
    return value


def extract(data, group):
    pg, entries = data.get("pg_config"), data.get("entries")
    if not isinstance(pg, dict) or group not in pg or not isinstance(pg[group], dict) or not isinstance(entries, list):
        raise ValueError("需要指定组的 pg_config 和 entries")
    ranks = pg[group].get("ranks")
    if isinstance(ranks, str):
        ranks = json.loads(ranks)
    if not isinstance(ranks, list) or not ranks:
        raise ValueError("缺少组成员")
    members = [integer(x, "rank") for x in ranks]
    if len(members) != len(set(members)):
        raise ValueError("组成员重复")
    desc = label(pg[group], "desc")
    observed, ignored = {}, 0
    for index, item in enumerate(entries):
        if not isinstance(item, dict):
            raise ValueError("entries 需要对象")
        pgid = item.get("process_group")
        if not isinstance(pgid, (list, tuple)) or len(pgid) != 2:
            raise ValueError("process_group 需要 [组名, 描述]")
        if str(pgid[0]) != group:
            continue
        if pgid[1] != desc:
            raise ValueError("组描述与配置不一致")
        name = label(item, "profiling_name").lower()
        token = name.rsplit(":", 1)[-1].replace("_", "").split()
        if not token:
            raise ValueError("无效的 profiling_name")
        op = token[0]
        if item.get("is_p2p") or op in ("send", "recv", "sendrecv"):
            ignored += 1
            continue
        seq = integer(item.get("collective_seq_id"), "collective_seq_id")
        observed.setdefault(seq, []).append(dict(index=index, op=name, sizes=item.get("input_sizes"),
                                                    dtypes=item.get("input_dtypes"), state=item.get("state"),
                                                    record_id=item.get("record_id"), pg_id=item.get("pg_id")))
    return members, desc, observed, ignored


def progress(data, seqs):
    # pg_config keys are group names. pg_status is keyed by the local process-group id.
    ids = {str(row["pg_id"]) for rows in seqs.values() for row in rows if row.get("pg_id") is not None}
    pg_id = next(iter(ids)) if len(ids) == 1 else None
    statuses = data.get("pg_status")
    status = statuses.get(pg_id) if isinstance(statuses, dict) and pg_id is not None else None

    def latest(field):
        raw = status.get("last_" + field + "_collective") if isinstance(status, dict) else None
        return int(raw) if str(raw).isdecimal() else None

    queued, done = latest("enqueued"), latest("completed")
    outstanding = sorted(seq for seq, rows in seqs.items() if len(rows) == 1
                         and rows[0]["state"] in ("scheduled", "started") and (done is None or seq > done))
    return dict(local_pg_id=pg_id, last_enqueued=queued, last_started=latest("started"), last_completed=done,
                completion_behind=queued > done if queued is not None and done is not None else None,
                outstanding_count=len(outstanding), first_outstanding=outstanding[0] if outstanding else None)


def analyze(args):
    views, paths, identity, ignored = {}, set(), None, 0
    progress_by_rank = {}
    for arg in args.dumps:
        tag, _, filename = arg.partition("=")
        rank, path = integer(int(tag), "rank"), Path(filename).resolve()
        if rank in views or path in paths:
            raise ValueError("每个进程需要独立转储文件")
        data = getattr(args, "loaded", {}).get(path) or read_object(path)
        members, desc, seqs, count = extract(data, args.group)
        if rank not in members or (identity and identity != (members, desc)):
            raise ValueError("提供的 Rank 与组成员或各端组定义不一致")
        if "rank" in data and integer(data["rank"], "rank") != rank:
            raise ValueError("文件内外的 Rank 不符")
        identity = (members, desc)
        ignored += count
        views[rank] = seqs
        progress_by_rank[rank] = progress(data, seqs)
        paths.add(path)
    if not views:
        raise ValueError("选定的组没有进程记录")
    missing = sorted(set(members) - views.keys())
    issues, incomplete, checked, sizes_unknown = [], [], 0, []
    for seq in sorted(set().union(*(r.keys() for r in views.values()))):
        calls = {rank: view.get(seq, []) for rank, view in views.items()}
        if missing or any(len(rows) != 1 or "coalesc" in rows[0]["op"] for rows in calls.values()):
            incomplete.append(seq)
            continue
        ops = {k: v[0] for k, v in calls.items()}
        names = {v["op"] for v in ops.values()}
        checked += 1
        if len(names) > 1:
            issues.append(dict(seq=seq, kind="operation", calls=ops))
        elif next(iter(names)).rsplit(":", 1)[-1].replace("_", "") == "allreduce":
            sizes = [v["sizes"] for v in ops.values()]
            if not all(isinstance(s, list) and s for s in sizes):
                sizes_unknown.append(seq)
            elif any(s != sizes[0] for s in sizes):
                issues.append(dict(seq=seq, kind="allreduce_shape", calls=ops))
            dtypes = [v["dtypes"] for v in ops.values()]
            if all(isinstance(ds, (tuple, list)) and ds for ds in dtypes) and any(ds != dtypes[0] for ds in dtypes):
                issues.append(dict(seq=seq, kind="allreduce_dtype", calls=ops))
    last_completed = {rank: max((seq for seq, calls in seqs.items()
                                 if len(calls) == 1 and calls[0]["state"] == "completed"), default=None)
                      for rank, seqs in views.items()}
    first = issues[0] if issues else None
    details = [f"未覆盖的 Rank {missing}，缺失或不唯一的序号 {incomplete[:12]}，忽略 P2P {ignored} 条"]
    details.append(f"各进程最后可见 completed 序号 {last_completed}")
    pending = sorted(rank for rank, state in progress_by_rank.items()
                     if state["completion_behind"] or state["outstanding_count"])
    if pending:
        details.append(f"转储时仍有待确认完成的通信，Rank {pending[:20]}。未据此判定阻塞原因")
    if first:
        for rank, op in first["calls"].items():
            details.append(f"Rank {rank} entries[{op['index']}]　{op['op']}　{op['sizes']}")
    if sizes_unknown:
        details.append(f"缺少形状记录的 AllReduce 序号 {sizes_unknown[:12]}")
    return dict(progress=progress_by_rank, pending_ranks=pending,
                summary=(f"第一个可见不符在序号 {first['seq']}，{first['kind']}。" if first else
                         f"完整配对 {checked} 个序号，未发现可确认的不符。"),
                details=details, missing_ranks=missing, incomplete=incomplete, ignored_p2p=ignored,
                members=members, description=desc, last_completed=last_completed, unknown_shapes=sizes_unknown, checked=checked, differences=issues)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--group", required=True)
    parser.add_argument("dumps", nargs="+")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-failure-triage/collectives/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RecursionError, EOFError, TypeError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
