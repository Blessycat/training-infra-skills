"""Find persistent rank imbalance in Ascend exports, Kineto traces or rank-labelled training logs."""
import argparse
import csv
from decimal import DecimalException
import gzip
import math
from statistics import median
from pathlib import Path
import re
import zlib

import balance
import native_logs as logs
import skew
from trace_stream import Reader


def unique_rank(path, choices):
    available = {int(v) for v in choices if v is not None}
    if len(available) != 1:
        raise ValueError(f"{path} 缺少唯一全局 Rank 或不同标记冲突，不能使用设备号代替")
    return next(iter(available))


def csv_rank(path):
    guesses = [logs.origin(path)[2]]
    if re.fullmatch(r"r\d+\.csv", path.name):
        guesses.append(int(path.stem[1:]))
    for parent, mask in ((path.parent, "ascend_pytorch_profiler_*.db"),
                         (path.parent.parent, "profiler_info_*.json"),
                         (path.parent, "profiler_info_*.json")):
        for file in parent.glob(mask):
            suffix = file.stem.rsplit("_", 1)[-1]
            if suffix.isdecimal():
                guesses.append(int(suffix))
    return unique_rank(path, guesses)


def duration_trace(path, prefix=None):
    pattern = re.compile(re.escape(prefix or "ProfilerStep#") + r"(\d+)")
    steps, seen = {}, set()
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as stream:
        reader = Reader(stream)
        for i, item in enumerate(reader.events()):
            if item.get("ph") != "X":
                continue
            if item.get("cat") in {"kernel", "gpu_memcpy", "gpu_memset", "memset", "memcpy"}:
                continue
            marker = pattern.fullmatch(str(item.get("name", "")))
            if not marker:
                continue
            seen.add((item.get("pid"), item.get("tid")))
            step, duration = int(marker[1]), float(item["dur"])
            if step in steps or len(seen) != 1 or duration <= 0 or not math.isfinite(duration):
                raise ValueError(f"{path} 中存在不同线程、重复步号或无效步时")
            steps[step] = dict(us=duration, event=i, file=str(path))
        info = reader.distributed_info
    rank = unique_rank(path, [logs.origin(path)[2], info.get("rank") if isinstance(info, dict) else None])
    if not steps:
        raise ValueError(f"{path} 没有对应的训练步标记，核对 --step-prefix")
    return rank, steps


def parse_ranks(text):
    if text is None:
        return None
    ranks = [int(v) for v in text.split(",")]
    if len(set(ranks)) != len(ranks) or min(ranks) < 0:
        raise ValueError("需要不重复的全局进程编号")
    return ranks


def durations(data, ranks, args):
    complete, missing, deltas, hits = [], [], [], {}
    for step in sorted(set().union(*(rows.keys() for rows in data.values()))):
        absent = sorted(r for r in ranks if step not in data.get(r, {}))
        if absent:
            missing.append(dict(step=step, missing=absent))
            continue
        complete.append(step)
        measured = {r: data[r][step]["us"] for r in ranks}
        if len(ranks) == 2:
            medians = dict(zip(ranks, reversed(list(measured.values()))))
        else:
            medians = skew.peer_medians(measured)
        for rank in ranks:
            extra = measured[rank] - medians[rank]
            deltas.append(dict(rank=rank, step=step, extra_us=extra, peer_us=medians[rank],
                               source=data[rank][step]))
            if extra >= args.min_extra_us:
                hits.setdefault(rank, []).append(step)
    repeated = [dict(rank=r, signal="longer_step" if len(ranks) >= 3 else "pair_delta", steps=ids)
                for r, ids in hits.items() if len(ids) >= args.min_steps]
    details = [f"Rank {e['rank']}　{e['signal']}　Step {e['steps'][:16]}" for e in repeated]
    for rank in ranks[:12]:
        vals = [data[rank][s]["us"] for s in complete]
        if vals:
            details.append(f"Rank {rank}　观察 {len(vals)} 步，中位数 {median(vals):.2f} µs，最大 {max(vals):.2f} µs")
    if len(ranks) == 2:
        details.append("只有两个进程，仅描述两侧差值，不判定异常进程")
    if len(complete) < args.min_steps:
        details.append("完整步不足，无法确认反复性")
    details.extend(f"Step {d['step']} 缺 Rank {d['missing'][:12]}" for d in missing[:8])
    return dict(summary=f"完整步 {len(complete)} 个，跳过 {len(missing)} 个，重复信号 {len(repeated)} 项",
                ranks=ranks, complete=complete, skipped=missing, deltas=deltas, repeated=repeated, details=details,
                min_extra_us=args.min_extra_us, min_steps=args.min_steps)


def load_steps(args):
    requested = parse_ranks(args.ranks)
    root = args.source
    if root.is_dir():
        tables = logs.files(root, lambda f: f.name == "step_trace_time.csv" or re.fullmatch(r"r\d+\.csv", f.name))
        traces = logs.files(root, lambda f: f.name.lower().removesuffix(".gz").endswith(
            (".pt.trace.json", ".trace.json", "trace_view.json", "trace.json")))
    else:
        tables, traces = [], []
    mode = args.kind
    if mode == "auto" and args.step_prefix:
        mode = "trace"
    if mode == "auto" and args.field:
        mode = "logs"
    if mode == "auto":
        mode = "ascend" if tables else "trace" if traces else "logs"
    if args.step_prefix and mode != "trace":
        raise ValueError("--step-prefix 仅适用于 Trace")
    if args.field and mode != "logs":
        raise ValueError("--field 仅适用于日志")
    data, files = {}, {}

    def accept(rank, file):
        if requested is not None and rank not in requested:
            return False
        if rank in files:
            raise ValueError(f"Rank {rank} 出现多份记录，请指定单次采集或单次重启")
        files[rank] = str(file)
        return True

    if mode == "ascend":
        for path in tables:
            accept(csv_rank(path), path)
    elif mode == "trace":
        for path in traces:
            rank, series = duration_trace(path, args.step_prefix)
            if accept(rank, path):
                data[rank] = series
    else:
        attempts = set()
        for stream in logs.streams(root, attempt=args.attempt, fields=("step_s",), mapping=args.field):
            head = stream[0]
            rank = head["rank"]
            if rank is None:
                raise ValueError(f"{head['file']} 缺少全局 Rank，本地编号不能自动映射")
            if not accept(rank, head["file"]):
                continue
            attempts.add(head["attempt"])
            values, previous = {}, -1
            for row in stream:
                if row["step"] <= previous or not logs.finite(row["step_s"]) or row["step_s"] <= 0:
                    raise ValueError("步号重复、回退或步时无效，请区分启动尝试")
                previous = row["step"]
                values[previous] = dict(us=row["step_s"] * 1e6, file=row["file"], line=row["line"])
            data[rank] = values
        if len(attempts) > 1:
            raise ValueError("存在多次尝试，不能混合不同重启")
    ranks = requested or sorted(files)
    if not files or len(ranks) < 2:
        raise ValueError("需要至少两个全局 Rank 的逐步时间。聚合吞吐或单卡日志无法推导跨进程差异")
    if mode == "ascend":
        params = argparse.Namespace(ranks=",".join(map(str, ranks)), min_steps=args.min_steps,
                                    min_extra_us=args.min_extra_us,
                                    exports=[f"{r}={name}" for r, name in files.items()])
        result = skew.analyze(params)
    else:
        result = durations(data, ranks, args)
    result.update(mode=mode, files=files, inferred_group=requested is None)
    return result


def expert_data(path, args):
    with path.open(encoding="utf-8-sig", newline="") as source:
        first = next(csv.DictReader(source), None)
    if not first:
        raise ValueError("路由计数为空")
    experts = args.experts or int(first.get("experts") or 0)
    ep = args.ep or int(first.get("ep") or 0)
    if not experts or not ep:
        raise ValueError("旧版路由统计需要 --experts 和 --ep，采集器会自动记录两项")
    return balance.analyze(argparse.Namespace(csv=path, experts=experts, ep=ep,
                                             tokens=args.tokens, top_k=args.top_k))


def analyze(args):
    if not math.isfinite(args.min_extra_us) or args.min_extra_us <= 0 or args.min_steps < 2:
        raise ValueError("时间阈值为正有限数，至少两步后才报告重复信号")
    timing = load_steps(args) if args.source else None
    experts = expert_data(args.expert_log, args) if args.expert_log else None
    if not timing and not experts:
        raise ValueError("提供多 Rank 采集、日志或 --expert-log")
    details, warnings, links = [], [], []
    if timing:
        details.extend(timing["details"][:24])
        if timing["inferred_group"]:
            warnings.append("比较可见进程，未确认完整组。对不同流水线或并行角色应按 --ranks 分组")
        warnings.append("较长的步时只用于筛选。日志可能是区间平均值，通信等待最长的进程可能在等其他进程")
    if experts:
        details.extend(experts["details"][:12])
        warnings.append("专家负载按路由记录的观测范围统计。未采集接收掩码时丢弃数和接收负载未知")
    if args.ep_ranks or args.aligned_steps:
        if not (args.aligned_steps and args.ep_ranks and timing and experts):
            raise ValueError("关联需要时间、路由统计、--ep-ranks 和 --aligned-steps")
        ids = parse_ranks(args.ep_ranks)
        if len({row["group"] for row in experts["groups"]}) != 1 or not set(ids) <= set(timing["ranks"]):
            raise ValueError("需要单个 EP 组及其实际全局 Rank 顺序")
        repeated = {(e["rank"], step) for e in timing["repeated"] for step in e["steps"]}
        for row in experts["groups"]:
            if len(row["routed_by_rank"]) != len(ids):
                raise ValueError("EP 映射长度错误")
            for local, rank in enumerate(ids):
                if (rank, row["step"]) in repeated:
                    links.append(dict(rank=rank, step=row["step"], layer=row["layer"],
                                      routed=row["routed_by_rank"][local], accepted=(
                                          row["accepted_by_rank"][local] if row["accepted_by_rank"] else None)))
        details.append(f"同组同一步号可对照的重复信号 {len(links)} 条，不能据此确定因果")
    titles = [r["summary"] for r in (timing, experts) if r]
    return dict(schema="training-rank-skew/report/v1", timing=timing, experts=experts,
                aligned=links, summary="　".join(titles), details=details, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path, nargs="?")
    parser.add_argument("--kind", choices=("auto", "logs", "ascend", "trace"), default="auto")
    parser.add_argument("--ranks", help="同角色全局 Rank，逗号分隔")
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--step-prefix", help="Trace 步标记的固定前缀，后接十进制步号")
    parser.add_argument("--min-extra-us", type=float, default=1000, help="筛选阈值，默认 1000 µs")
    parser.add_argument("--min-steps", type=int, default=2)
    parser.add_argument("--expert-log", type=Path)
    for flag in ("experts", "ep", "tokens", "top-k"):
        parser.add_argument("--" + flag, type=int)
    parser.add_argument("--aligned-steps", action="store_true")
    parser.add_argument("--ep-ranks", help="EP 局部序号对应的全局 Rank 列表")
    parser.add_argument("--json", action="store_true")
    logs.add_fields(parser, targets={"step_s", "step_ms", "step_us", "phase"})
    args = parser.parse_args()
    if args.step_prefix is not None and (not args.step_prefix.strip() or not args.source):
        parser.error("需要采集目录和非空的步标记前缀")
    if args.field and not args.source:
        parser.error("--field 需要提供日志路径")
    try:
        logs.report(analyze(args), args.json)
    except (ValueError, OSError, KeyError, TypeError, OverflowError, RecursionError,
            csv.Error, DecimalException, EOFError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
