"""Read a job directory, merged logs, torchelastic errors and optional Flight Recorder dumps."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import collectives
import native_logs as logs
from triage import PATTERNS, timestamp

EXTRA = [
    ("rendezvous", re.compile(r"Rendezvous.*(?:Error|Timeout)|Address already in use|TCPStore.*(?:fail|timeout)", re.I)),
    ("network", re.compile(r"connection (?:closed by peer|reset|refused)|socket timeout|NET/IB.*(?:WARN|error)", re.I)),
    ("checkpoint", re.compile(r"CheckpointException|PytorchStreamReader|PytorchStreamWriter|unexpected pos", re.I)),
    ("python", re.compile(r"\b(?:\w*(?:Error|Exception)|Exception)\s*:")),
    ("traceback", re.compile(r"Traceback \(most recent call last\)")),
    ("exit", re.compile(r"SIGBUS\b|Killed\s*$|signal 9\b|cancelled.*time limit", re.I)),
]
RANK_FILE = re.compile(r"(?:^|[_-])(?:rank[_-]?|r)?(\d+)(?:\.(?:json|bin|pickle|pkl))?$", re.I)


def elastic(path):
    with logs.opener(path) as source:
        value = json.load(source)
    if not isinstance(value, dict):
        raise ValueError(f"{path} 不是 torchrun error.json")
    attempt, local, rank = logs.origin(path)
    raw = value.get("message", {})
    detail = raw.get("extraInfo", {}) if isinstance(raw, dict) else {}
    if not isinstance(detail, dict):
        detail = {}
    message = raw.get("message", "") if isinstance(raw, dict) else str(raw)
    epoch = detail.get("timestamp", value.get("timestamp"))
    stamp = datetime.fromtimestamp(float(epoch), timezone.utc).isoformat(timespec="microseconds") if epoch else None
    line = f"{message} {detail.get('py_callstack', '')}"
    yield dict(file=str(path), rank=rank, local_rank=local, attempt=attempt, time=stamp, line=1,
               field="message"), line


def scan(path, args):
    groups, attempts = {}, set()
    for file in logs.log_files(path):
        if file.name.removesuffix(".gz") == "trainer_state.json":
            continue
        is_error = file.name.removesuffix(".gz") == "error.json"
        for meta, line in (elastic(file) if is_error else logs.lines(file, args.field)):
            if args.attempt is not None and meta["attempt"] != args.attempt:
                continue
            attempts.add(meta["attempt"])
            key = (str(file), meta["rank"], meta["local_rank"], meta["attempt"])
            group = groups.setdefault(key, dict(file=str(file), rank=meta["rank"], local_rank=meta["local_rank"],
                                                attempt=meta["attempt"], counts=Counter(), first={},
                                                last_step=None, last_time=None, clock_reversed=False))
            stamp = meta["time"] if is_error else timestamp(line)
            if stamp and group["last_time"] and stamp < group["last_time"]:
                group["clock_reversed"] = True
            if stamp:
                group["last_time"] = stamp
            step = logs.STEP.search(line)
            projected = meta.pop("projection", {})
            if not is_error and projected.get("step") is not None:
                group["last_step"] = logs.integer(projected["step"], "step")
            elif step and not is_error and "step" not in (args.field or {}):
                group["last_step"] = int(step[1].replace(",", ""))
            kind = next((key for key, pat in PATTERNS if pat.search(line)), None)
            if not kind:
                kind = next((key for key, pat in EXTRA if pat.search(line)), None)
            if not kind and args.error_marker and args.error_marker in line:
                kind = "project_marker"
            if not kind:
                continue
            item = dict(meta, kind=kind, utc=stamp, last_step=group["last_step"])
            if kind == "collective":
                seq = re.search(r"\bSeqNum\s*[:=]\s*(\d+)", line, re.I)
                if seq:
                    item["seq"] = int(seq[1])
            group["counts"][kind] += 1
            group["first"].setdefault(kind, item)
    if not groups:
        raise ValueError("选定的尝试没有非空日志")
    if len(attempts - {None}) > 1:
        raise ValueError("存在多个 attempt，请选择单次运行或指定 --attempt")
    ranks = sorted({s["rank"] for s in groups.values() if s["rank"] is not None})
    issues = []
    if args.world_size is not None:
        if not 1 <= args.world_size <= 1000000 or (ranks and ranks[-1] >= args.world_size):
            raise ValueError("world size 无效或与日志 Rank 冲突")
        missing = sorted(set(range(args.world_size)) - set(ranks))
        if missing:
            issues.append(f"缺少 {len(missing)} 个全局 Rank 的日志，前 20 个为 {missing[:20]}")
    else:
        missing = None
        issues.append("未指定 world size，无法确认进程覆盖")
    events = [e for s in groups.values() for e in s["first"].values()]
    if any(e["rank"] is None for e in events):
        issues.append("有异常未标明全局 Rank，保留本地进程号和文件来源")
    if not args.clocks_aligned:
        issues.append("未确认跨机时钟对齐")
    if any(not e["utc"] for e in events) or any(s["clock_reversed"] for s in groups.values()):
        issues.append("时间戳缺失、没有时区或时钟回退")
    if not issues:
        events.sort(key=lambda e: e["utc"])
    earliest = None
    if events and not issues:
        if len(events) == 1 or events[0]["utc"] < events[1]["utc"]:
            earliest = events[0]
        else:
            issues.append("最早异常时间相同，无法排出先后")
    return dict(ranks=ranks, missing=missing, events=events, streams=list(groups.values()),
                first_observed=earliest, warnings=issues)


def fr_candidate(path):
    name = path.name.lower().removesuffix(".gz")
    if name.endswith(".json") and name not in {"error.json", "trainer_state.json"}:
        if path.suffix == ".gz":
            return "rank" in name or "dump" in name
        with path.open("rb") as src:
            head = src.read(65536)
        return b'"pg_config"' in head or (b'"entries"' in head and b'"process_group"' in head)
    return bool(re.search(r"(?:dump|trace|rank|^fr)[_-]*(?:rank[_-]?)?\d+(?:\.(?:pickle|pkl|bin))?$", name))


def flight(path, group):
    files = logs.files(path, fr_candidate)
    if not files:
        raise ValueError("找不到 Flight Recorder 转储")
    seen, loaded, groups = {}, {}, set()
    for source in files:
        doc = collectives.read_object(source)
        if not isinstance(doc.get("pg_config"), dict) or "entries" not in doc:
            raise ValueError(f"{source} 缺少 pg_config 或 entries")
        embedded = doc.get("rank")
        inferred = logs.origin(source)[2]
        hit = RANK_FILE.search(source.name.removesuffix(".gz"))
        if inferred is None and hit:
            inferred = int(hit[1])
        rank = embedded if embedded is not None else inferred
        if type(rank) is not int or rank < 0:
            raise ValueError(f"{source} 无法识别全局 Rank，可用 collectives.py 的 RANK=PATH")
        if inferred is not None and rank != inferred or rank in seen:
            raise ValueError(f"{source} Rank 冲突或同一 Rank 存在多个转储")
        seen[rank] = source.resolve()
        groups.update(doc["pg_config"])
        loaded[source.resolve()] = doc

    def one_group(target):
        specs = [f"{rank}={file}" for rank, file in sorted(seen.items()) if target in loaded[file]["pg_config"]]
        if not specs:
            raise ValueError("指定进程组没有转储")
        result = collectives.analyze(argparse.Namespace(dumps=specs, group=target, loaded=loaded))
        result.update(group=target, sources=specs)
        return result

    if not groups:
        raise ValueError("缺少进程组定义")
    if group is not None or len(groups) == 1:
        return one_group(group if group is not None else next(iter(groups)))
    by_group, rejected, details, differences = {}, {}, [], []
    for target in sorted(groups):
        try:
            item = one_group(target)
        except ValueError as exc:
            rejected[target] = str(exc)
            details.append(f"组 {target}　无法配对　{exc}")
            continue
        by_group[target] = item
        differences.extend(dict(group=target, **row) for row in item["differences"])
        if item["pending_ranks"]:
            details.append(f"组 {target}　完成进度待复核的 Rank {item['pending_ranks'][:12]}")
        if item["differences"] or item["incomplete"] or item["missing_ranks"]:
            details.append(f"组 {target} {item['description']}　{item['summary']}　{item['details'][0]}")
    if not by_group:
        raise ValueError("没有可分析的进程组，请核实转储版本及组定义")
    checked = sum(item["checked"] for item in by_group.values())
    pending_groups = [name for name, item in by_group.items() if item["pending_ranks"]]
    return dict(group="全部", groups=by_group, rejected=rejected, differences=differences, checked=checked,
                pending_groups=pending_groups,
                summary=f"读取 {len(seen)} 份转储，分析 {len(by_group)} 组，跳过 {len(rejected)} 组，"
                        f"完整配对 {checked} 个序号，发现 {len(differences)} 项差异，{len(pending_groups)} 组完成进度待复核。",
                details=details[:30])


def analyze(args):
    if (args.error_marker is not None or args.field) and not args.log:
        raise ValueError("日志字段或项目异常标记需要提供作业日志")
    if args.error_marker is not None and not args.error_marker.strip():
        raise ValueError("项目异常标记不能为空")
    if not args.log and not args.flight:
        raise ValueError("提供日志或 --flight 转储路径")
    run = scan(args.log, args) if args.log else None
    fr = flight(args.flight, args.group) if args.flight else None
    details, warnings = [], []
    if run:
        warnings.extend(run["warnings"])
        if args.error_marker:
            warnings.append("project_marker 为日志字面量匹配，需回到打印分支确认失败条件")
        earliest = run["first_observed"]
        if earliest:
            details.append(f"可排序记录中最早可见 Rank {earliest['rank']} 的 {earliest['kind']}，不等于根因")
        else:
            details.append("各进程独立报告，不判定全局先后")
        for e in run["events"][:32]:
            label = (f"Rank {e['rank']}" if e["rank"] is not None else
                     f"local_rank {e['local_rank']}" if e["local_rank"] is not None else "进程未知")
            details.append(f"{label}　{e['kind']}　{e['time'] or '时间未知'}　{logs.where(e)}　最近步号 {e['last_step']}")
        if not run["events"]:
            warnings.append("没有匹配到已知异常，无法证明作业正常")
    if fr:
        details.extend([f"进程组 {fr['group']}　{fr['summary']}", *fr["details"]])
        warnings.append("按同一进程组和序号配对。转储缺项、环形缓冲截断及等待状态不能单独证明故障源")
    return dict(schema="training-failure-triage/incident/v1", logs=run, flight=fr,
                summary=f"异常类别首条记录 {len(run['events']) if run else 0} 条，"
                        f"通信分歧 {len(fr['differences']) if fr else '未检查'}",
                details=details, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("log", type=Path, nargs="?", help="原始日志、合并日志或 torchrun 日志目录")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--world-size", type=int)
    parser.add_argument("--clocks-aligned", action="store_true")
    parser.add_argument("--flight", type=Path, help="同一次作业的 Flight Recorder 文件或目录")
    parser.add_argument("--group", help="转储里的 process group 名称")
    parser.add_argument("--json", action="store_true")
    logs.add_fields(parser, targets=set())
    parser.add_argument("--error-marker", help="项目源码确认的异常日志固定片段，按字面值匹配")
    args = parser.parse_args()
    try:
        if args.group is not None and not args.flight:
            raise ValueError("--group 需要 --flight")
        logs.report(analyze(args), args.json)
    except (ValueError, OSError, OverflowError, RecursionError, TypeError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
