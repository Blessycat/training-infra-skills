"""长训练有效产出与重算成本。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import csv
import math
from collections import defaultdict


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
    allowed = {"queue", "startup", "committed", "replay", "checkpoint", "restore", "idle"}
    costs, durations = defaultdict(float), defaultdict(float)
    bounds, kept, replayed = [], 0, 0
    unit = None
    with args.segments.open(encoding="utf-8-sig", newline="") as f:
        for line, row in table(f):
            if unit is None:
                units = [k for k in ("samples", "tokens") if k in row]
                if len(units) != 1:
                    raise ValueError("区间表应提供且只提供一个工作量列 samples 或 tokens")
                unit = units[0]
            if not all(row.get(k) for k in ("start_s", "end_s", "devices", "kind", unit)):
                raise ValueError(f"第 {line} 行存在缺失字段")
            a, b = float(row["start_s"]), float(row["end_s"])
            n, kind, count = int(row["devices"]), row["kind"], int(row[unit])
            if not all(map(math.isfinite, (a, b))) or a < 0 or b <= a or n < 0 or count < 0 or kind not in allowed:
                raise ValueError("区间、类别、卡数或工作量无效")
            if (n == 0) != (kind == "queue") or (count > 0) != (kind in ("committed", "replay")):
                raise ValueError("排队应为零卡，只有提交和重算区段有正工作量")
            bounds.append((a, b))
            durations[kind] += b - a
            costs[kind] += n * (b - a) / 3600
            if kind == "committed":
                kept += count
            elif kind == "replay":
                replayed += count
    if not bounds:
        raise ValueError("没有时间段")
    bounds.sort()
    gaps = []
    for (_, left), (right, _) in zip(bounds, bounds[1:]):
        if left > right:
            raise ValueError("区间重叠，不能重复计入资源占用")
        if right > left:
            gaps.append([left, right])
    spent = sum(costs.values())
    elapsed = bounds[-1][1] - bounds[0][0]
    rate = kept / elapsed if not gaps else None
    cost = spent * 1e6 / kept if kept and not gaps else None
    fraction = costs.get("committed", 0) / spent if spent and not gaps else None
    label = "样本" if unit == "samples" else "token"
    details = [f"{k}　{durations[k]:g} 秒，{costs[k]:.4f} 卡时" for k in sorted(costs)]
    if gaps:
        details.append(f"遗漏区间 {gaps[:10]}，无法核定整轮吞吐和单位卡时")
    else:
        details.append(f"有效吞吐 {rate:g} {label}/s，每百万{label}卡时 {cost if cost is not None else '未知'}")
    return dict(summary=f"已记录 {spent:.4f} 卡时，最终生效 {kept} 个{label}，重算 {replayed} 个。",
                details=details, recorded_device_hours=spent, by_kind_hours=costs, work_unit=unit,
                committed_units=kept, replayed_units=replayed,
                committed_tokens=kept if unit == "tokens" else None,
                replayed_tokens=replayed if unit == "tokens" else None,
                committed_samples=kept if unit == "samples" else None,
                replayed_samples=replayed if unit == "samples" else None,
                committed_fraction=fraction, gaps=gaps, effective_rate=rate,
                device_hours_per_million=cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("segments", type=Path)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-goodput/v1"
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
