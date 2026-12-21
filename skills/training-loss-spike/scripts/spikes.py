"""Loss 与梯度尖刺定位。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
from collections import deque
import csv
import math
from statistics import median


def points(args):
    with args.input.open(encoding="utf-8-sig", newline="") as f:
        if args.side:
            data = json.load(f)
            if not isinstance(data, dict) or data.get("schema") != "training-run-compare/v1" or not isinstance(data.get("pairs"), list):
                raise ValueError("需要 training-run-compare/v1 报告")
            for pair in data["pairs"]:
                row = pair.get(args.side) if isinstance(pair, dict) else None
                if not isinstance(row, dict) or any(type(row.get(k)) is not int for k in ("line", "step")):
                    raise ValueError("无效的对比记录")
                bad = row.get("nonfinite", [])
                if not isinstance(bad, list):
                    raise ValueError("非有限字段格式错误")
                val = float("nan") if args.metric in bad else row.get(args.metric)
                if type(val) not in (float, int):
                    raise ValueError(f"第 {row['line']} 行缺少指标")
                yield row["step"], val, row["line"]
        else:
            for line, row in table(f):
                step = row.get("step", row.get("Step"))
                if not step or not row.get(args.metric):
                    raise ValueError(f"第 {line} 行缺步号或指标")
                yield int(step), float(row[args.metric]), line


def table(stream, **opts):
    reader = csv.DictReader(stream, strict=True, **opts)
    fields = reader.fieldnames or []
    if not fields or len(fields) != len(set(fields)) or any(not x.strip() for x in fields):
        raise ValueError("缺少表头、列名为空或重复")
    for row in reader:
        if None in row or None in row.values():
            raise ValueError(f"第 {reader.line_num} 行列数与表头不一致")
        yield reader.line_num, row


def analyze(args):
    if not math.isfinite(args.factor) or args.factor <= 1 or args.history < 1:
        raise ValueError("需要正窗口长度和大于 1 的有限倍数")
    if args.absolute is not None and (args.absolute < 0 or not math.isfinite(args.absolute)):
        raise ValueError("绝对上限无效")
    window = deque(maxlen=args.history)
    last, checked, count, flags = -1, 0, 0, []
    for step, value, line in points(args):
        if step <= last:
            raise ValueError(f"第 {line} 行步号无效或发生回退，请先按重试和 Rank 分段")
        count += 1
        last = step
        if not math.isfinite(value):
            flags.append(dict(step=step, line=line, kind="nonfinite"))
            window.clear()
            continue
        level = median(window) if len(window) == args.history else None
        if level and level > 0:
            checked += 1
        if args.absolute is not None and abs(value) > args.absolute:
            flags.append(dict(step=step, line=line, kind="absolute", value=value, baseline=level))
        elif level and abs(value) > args.factor * level:
            flags.append(dict(step=step, line=line, kind="relative", value=value, baseline=level))
        window.append(abs(value))
    if not count:
        raise ValueError("没有观测点")
    details = [f"更新 {f['step']}，原第 {f['line']} 行，{f['kind']}，历史基线 {f.get('baseline')}" for f in flags[:12]]
    return dict(summary=f"{count} 个点中 {checked} 个可做历史比较，发现 {len(flags)} 个候选异常。",
                details=details, points=count, relative_checked=checked, events=flags)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input", type=Path)
    parser.add_argument("--metric", required=True)
    parser.add_argument("--history", required=True, type=int)
    parser.add_argument("--factor", required=True, type=float)
    parser.add_argument("--absolute", type=float)
    parser.add_argument("--side", choices=["a", "b"])
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-loss-spike/v1"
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
