"""Loss 与梯度尖刺定位。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
from collections import deque
import csv
import math
from statistics import median


def unique(pairs):
    row = {}
    for key, value in pairs:
        if key in row:
            raise ValueError("记录中有重复列名")
        row[key] = value
    return row


def records(stream, args):
    if args.side:
        data = json.load(stream, object_pairs_hook=unique)
        if (not isinstance(data, dict) or data.get("schema") != "training-run-compare/v1"
                or not isinstance(data.get("pairs"), list)):
            raise ValueError("需要 training-run-compare/v1 报告")
        for pair in data["pairs"]:
            row = pair.get(args.side) if isinstance(pair, dict) else None
            if not isinstance(row, dict) or type(row.get("line")) is not int:
                raise ValueError("无效的对比记录")
            markers = row.get("nonfinite", [])
            if not isinstance(markers, list):
                raise ValueError("非有限字段格式错误")
            if args.metric in markers:
                row = dict(row)
                row[args.metric] = float("nan")
            yield row["line"], row
        return
    if args.input.suffix.lower() in {".jsonl", ".ndjson"}:
        for line, raw in enumerate(stream, 1):
            if raw.strip():
                try:
                    row = json.loads(raw, object_pairs_hook=unique)
                except ValueError as exc:
                    raise ValueError(f"第 {line} 行 JSON 格式错误") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"第 {line} 行需要指标对象")
                yield line, row
        return
    yield from table(stream)


def points(args):
    with args.input.open(encoding="utf-8-sig", newline="") as stream:
        for line, row in records(stream, args):
            if args.step_field is None and "step" in row and "Step" in row:
                raise ValueError("存在两列步号，请显式指定 --step-field")
            field = args.step_field or ("step" if "step" in row else "Step")
            step, value = row.get(field), row.get(args.metric)
            if not (type(step) is int or isinstance(step, str) and step.strip().isdecimal()):
                raise ValueError(f"第 {line} 行缺少有效步号")
            if type(value) not in (str, float, int):
                raise ValueError(f"第 {line} 行指标缺失或无效")
            try:
                metric = float(value)
            except ValueError as exc:
                raise ValueError(f"第 {line} 行指标不是数值") from exc
            group = tuple(row.get(name) for name in args.group_by)
            if not all(type(key) is int or isinstance(key, str) and key.strip() and key.isprintable()
                       for key in group):
                raise ValueError(f"第 {line} 行分组字段缺失或无效")
            yield group, int(step), metric, line


def table(stream, **opts):
    reader = csv.DictReader(stream, strict=True, **opts)
    fields = reader.fieldnames or []
    if not fields or len(fields) != len(set(fields)) or any(not x.strip() for x in fields):
        raise ValueError("缺少表头、列名为空或重复")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"第 {reader.line_num} 行列数与表头不一致")
        yield reader.line_num, row


def analyze(args, series=None):
    if (args.history is None) != (args.factor is None):
        raise ValueError("--history 与 --factor 应同时指定")
    if args.history is not None and (not math.isfinite(args.factor) or args.factor <= 1 or args.history < 1):
        raise ValueError("需要正窗口长度和大于 1 的有限倍数")
    if args.absolute is not None and (args.absolute < 0 or not math.isfinite(args.absolute)):
        raise ValueError("绝对上限无效")
    if len(args.group_by) != len(set(args.group_by)):
        raise ValueError("分组字段重复")
    states, checked, count, flags = {}, 0, 0, []
    for group, step, value, line in (points(args) if series is None else series):
        if group not in states:
            states[group] = {"last": -1, "previous": None, "window": deque(maxlen=args.history or 0)}
        state = states[group]
        window = state["window"]
        if step <= state["last"]:
            raise ValueError(f"第 {line} 行步号重复或回退，请区分进程、重启和阶段")
        state["last"] = step
        count += 1
        event = dict(step=step, line=line, group=dict(zip(args.group_by, group)), previous=state["previous"])
        if not math.isfinite(value):
            flags.append(dict(event, kind="nonfinite"))
            window.clear()
            state["previous"] = None
            continue
        level = median(window) if args.history and len(window) == args.history else None
        if level is not None and not math.isfinite(level):
            raise ValueError("历史幅值超出计算范围")
        if level and level > 0:
            checked += 1
        if args.absolute is not None and abs(value) > args.absolute:
            flags.append(dict(event, kind="absolute", value=value, baseline=level))
        elif level and abs(value) > args.factor * level:
            flags.append(dict(event, kind="relative", value=value, baseline=level))
        state["previous"] = dict(step=step, line=line, value=value)
        window.append(abs(value))
    if not count:
        raise ValueError("没有观测点")
    details = []
    if args.factor is None and args.absolute is None:
        details.append("未指定阈值，仅检查 NaN 和无穷值。")
    for event in flags[:12]:
        group = f"{event['group']}　" if event["group"] else ""
        details.append(f"{group}步 {event['step']}，原第 {event['line']} 行，{event['kind']}，"
                       f"历史基线 {event.get('baseline')}")
    return dict(summary=f"{len(states)} 条曲线，{count} 个观测，{checked} 个可做历史比较，发现 {len(flags)} 个候选异常。",
                details=details, metric=args.metric, group_by=args.group_by, series=len(states),
                history=args.history, factor=args.factor, absolute=args.absolute,
                points=count, relative_checked=checked, events=flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--step-field", help="记录步号的字段名，默认 step 或 Step")
    parser.add_argument("--group-by", action="append", default=[], help="独立曲线标识字段，可重复指定")
    parser.add_argument("--history", type=int)
    parser.add_argument("--factor", type=float)
    parser.add_argument("--absolute", type=float)
    parser.add_argument("--side", choices=["a", "b"])
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-numerics-debug/spikes/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RecursionError, csv.Error) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
