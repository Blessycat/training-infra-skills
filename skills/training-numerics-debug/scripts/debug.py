"""Locate non-finite values or spikes in native logs and compare aligned runs or captured tensors."""
import argparse
import csv
import math
from pathlib import Path
import zlib

import native_logs as logs
import numeric
import spikes

METRICS = ("loss", "grad_norm", "lr", "loss_scale")


def inspect(args):
    columns = (args.metric,) if args.metric else METRICS
    streams = logs.streams(args.input, rank=args.rank, attempt=args.attempt, fields=columns, mapping=args.field)
    if not streams:
        raise ValueError("未读到带步号的指标，请指定单次训练日志或 Trainer 状态目录")
    if (args.absolute is not None or args.factor is not None) and not args.metric:
        raise ValueError("相对或绝对阈值需要 --metric，避免在不同单位之间共用阈值")
    details, flags, series = [], [], []
    warnings = []
    for rows in streams:
        if any(b["step"] < a["step"] for a, b in zip(rows, rows[1:])):
            raise ValueError(f"{rows[0]['file']} 步号回退，请按重启拆分")
        who = rows[0]
        source = {k: who[k] for k in ("file", "rank", "local_rank", "attempt")}
        series.append(dict(**source, first_step=rows[0]["step"], last_step=rows[-1]["step"], records=len(rows)))
        for col in columns:
            points = [(i, row) for i, row in enumerate(rows) if col in row]
            if not points:
                continue
            opts = argparse.Namespace(history=args.history, factor=args.factor, absolute=args.absolute,
                                      metric=col, group_by=[])
            data = (((), row["step"], float(row[col]), i) for i, row in points)
            result = spikes.analyze(opts, series=data)
            for raw in result["events"]:
                current = rows[raw["line"]]
                prior = raw.get("previous")
                previous = rows[prior["line"]] if prior else None
                flags.append(dict(metric=col, kind=raw["kind"], observed=current, previous=previous,
                                  baseline=raw.get("baseline"), value=current[col]))
    flags.sort(key=lambda e: (e["observed"]["file"], e["observed"]["step"], e["metric"]))
    for event in flags[:32]:
        row = event["observed"]
        context = " ".join(f"{k}={row[k]}" for k in ("lr", "loss_scale", "skipped", "clip") if k in row)
        last = event["previous"]
        who = f"Rank {row['rank']}" if row["rank"] is not None else "进程未标注"
        details.append(f"{logs.where(row)}　{who} step {row['step']} "
                       f"{event['metric']}={event['value']} {event['kind']}，"
                       f"上次有限值所在步 {last['step'] if last else '未知'}　{context}")
    if not flags:
        for item in series[:12]:
            details.append(f"{item['file']}　可见步 {item['first_step']} 至 {item['last_step']}，共 {item['records']} 条")
    if args.absolute is None and args.factor is None:
        warnings.append("未设置尖刺阈值，仅检查可见的非有限值")
    warnings.append("按文件、进程和重启独立判断，区间平均或稀疏打印只能约束异常出现的范围")
    return dict(schema="training-numerics-debug/logs/v1", series=series, events=flags, details=details,
                warnings=warnings, summary=f"{len(series)} 条指标流，{len(flags)} 个候选异常。")


def compare_logs(args):
    columns = [args.metric] if args.metric else ["loss", "grad_norm"]
    opts = dict(rank=args.rank, attempt=args.attempt, fields=columns)
    a = logs.one(args.input, mapping=args.field, **opts)
    b = logs.one(args.compare, mapping=args.field_b or args.field, **opts)
    if a[0]["rank"] != b[0]["rank"] or a[0]["local_rank"] != b[0]["local_rank"]:
        raise ValueError("两侧日志的进程标识不同")
    left, right = ({r["step"]: r for r in stream} for stream in (a, b))
    pairs = sorted(left.keys() & right.keys())
    rows, skipped, issue = [], [], None
    for step in pairs:
        x, y = left[step], right[step]
        for col in columns:
            if col not in x or col not in y:
                skipped.append(dict(step=step, metric=col))
                continue
            ref, actual = x[col], y[col]
            finite = logs.finite(ref) and logs.finite(actual)
            delta = abs(ref-actual) if finite else None
            bound = args.atol + args.rtol * abs(ref) if finite else None
            item = dict(step=step, metric=col, a=ref, b=actual, abs_error=delta, tolerance=bound,
                        source_a=logs.where(x), source_b=logs.where(y))
            if not issue and (not finite or delta > bound):
                issue = dict(item, kind="difference" if finite else "nonfinite")
            rows.append(item)
    if not rows:
        raise ValueError("没有双方共同记录的步号和指标")
    details = [f"共同步 {len(pairs)}，单侧记录 {len(left.keys() ^ right.keys())} 步，缺失指标 {len(skipped)} 项"]
    if issue:
        details.append(f"首处可见差异 step {issue['step']} {issue['metric']}　{issue['a']} → {issue['b']}　"
                       f"{issue['source_a']}，{issue['source_b']}")
    return dict(schema="training-numerics-debug/log-diff/v1", first_issue=issue, pairs=rows, skipped=skipped,
                only_a=sorted(left.keys()-right.keys()), only_b=sorted(right.keys()-left.keys()),
                summary=f"{len(rows)} 对指标，{'出现超差或非有限值' if issue else '可见值在容差内'}", details=details,
                warnings=["日志精度和归约范围会影响差值，相同步号不能证明输入和参数相同"])


def analyze(args):
    if args.field_b and not args.compare or args.tensors and (args.field or args.field_b):
        raise ValueError("字段选项仅用于日志，--field-b 需要对比日志")
    if args.compare:
        if args.atol is None or args.rtol is None or not all(math.isfinite(x) and x >= 0 for x in (args.atol, args.rtol)):
            raise ValueError("对比时明确给出非负有限的 --atol 和 --rtol")
        if any(v is not None for v in (args.history, args.factor, args.absolute)):
            raise ValueError("单次尖刺检查与两次运行比对请分别执行")
        if args.tensors:
            if args.metric or args.attempt is not None or args.rank is not None:
                raise ValueError("采样文件已包含模块、步号和进程标识")
            result = numeric.analyze(argparse.Namespace(reference=args.input, candidate=args.compare,
                                                        atol=args.atol, rtol=args.rtol))
            result.update(schema="training-numerics-debug/tensors/v1",
                          warnings=["只比较采样位置，调用顺序或输入不同将停止比对"])
            return result
        return compare_logs(args)
    if args.tensors or args.atol is not None or args.rtol is not None:
        raise ValueError("--tensors 和容差需要 --compare")
    if args.input.suffix.lower() == ".csv" and not args.field:
        if not args.metric or args.rank is not None or args.attempt is not None:
            raise ValueError("CSV 需要 --metric，分组字段请用 spikes.py")
        args.side, args.group_by, args.step_field = None, [], None
        result = spikes.analyze(args)
        result["schema"] = "training-numerics-debug/spikes/v1"
        return result
    return inspect(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("--metric", choices=METRICS)
    parser.add_argument("--rank", type=int)
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--history", type=int)
    parser.add_argument("--factor", type=float)
    parser.add_argument("--absolute", type=float)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--tensors", action="store_true", help="读取 capture.py 生成的配对切片")
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument("--json", action="store_true")
    logs.add_fields(parser, paired=True, targets={*METRICS, "clip", "skipped", "phase"})
    args = parser.parse_args()
    try:
        logs.report(analyze(args), args.json)
    except (ValueError, OSError, OverflowError, RecursionError, csv.Error, EOFError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
