"""强弱扩展与卡时效率。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import csv
import math
from statistics import median
from collections import defaultdict
from fractions import Fraction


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
    grouped, labels, amounts, seen = defaultdict(list), set(), set(), set()
    with args.table.open(encoding="utf-8-sig", newline="") as stream:
        for _, row in table(stream):
            if not all((row.get(k) or "").strip() for k in ("controls", "unit", "trial", "devices", "units", "seconds")):
                raise ValueError("缺少固定条件、计量单位或观测量")
            cards, total, seconds = int(row["devices"]), int(row["units"]), float(row["seconds"])
            if cards < 1 or total < 1 or seconds <= 0 or not math.isfinite(seconds):
                raise ValueError("卡数、工作量和秒数必须为有限正数")
            if (cards, row["trial"]) in seen:
                raise ValueError("同一规模试验编号重复")
            seen.add((cards, row["trial"]))
            labels.add((row["controls"], row["unit"]))
            amounts.add(Fraction(total, cards if args.mode == "weak" else 1))
            rate = total / seconds
            if not math.isfinite(rate) or rate <= 0:
                raise ValueError("吞吐超出范围")
            grouped[cards].append(rate)
    if len(labels) != 1 or len(amounts) != 1:
        raise ValueError("固定条件或工作量不符合所选扩展口径，不能合并")
    return summarize(grouped, args.base, args.mode, next(iter(labels))[1])


def summarize(grouped, base, mode, unit):
    if base not in grouped or len(grouped) < 2:
        raise ValueError("需要基线和至少一个其他规模")
    baseline = median(grouped[base])
    results, details = [], []
    for n, rates in sorted(grouped.items()):
        speed = median(rates)
        ratio = speed / baseline
        efficiency = ratio * base / n
        cost = n * 1e6 / 3600 / speed
        results.append(dict(devices=n, repeats=len(rates), minimum=min(rates), maximum=max(rates),
                            rate=speed, per_device=speed/n, speedup=ratio, efficiency=efficiency,
                            device_hours_per_million=cost))
        details.append(f"{n} 卡，{len(rates)} 次，中位吞吐 {speed:g}，{ratio:.3f} 倍，"
                       f"效率 {efficiency:.1%}，每百万单位 {cost:.4f} 卡时")
    return dict(summary=f"{mode} 扩展，以 {base} 卡为基线。", details=details,
                unit=unit, sizes=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("table", type=Path)
    parser.add_argument("--mode", choices=("strong", "weak"), required=True)
    parser.add_argument("--base", type=int, required=True)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-run-compare/scaling/v1"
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
