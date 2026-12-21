"""DataLoader 取数区间分析。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import gzip
import zlib
from decimal import Decimal, DecimalException
from trace_stream import Reader
import math
import re
from bisect import bisect_right


def events(path):
    opener = gzip.open if path.suffix.lower() == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig") as f:
        for index, event in enumerate(Reader(f).events()):
            if event.get("ph") == "X" and isinstance(event.get("name"), str):
                yield index, event


def span(event):
    t, d = event.get("ts"), event.get("dur")
    # The shared trace reader keeps fractional JSON times as Decimal.
    t = float(t) if isinstance(t, Decimal) else t
    d = float(d) if isinstance(d, Decimal) else d
    if not all(type(x) in (float, int) and math.isfinite(x) for x in (t, d)) or d < 0 or not math.isfinite(t + d):
        raise ValueError("ts 或 dur 无效，需使用微秒")
    return t, t + d


def union_us(spans):
    total = 0
    right = None
    for a, b in sorted(spans):
        start = a if right is None else max(a, right)
        total += max(0, b - start)
        right = b if right is None else max(b, right)
    return total


def analyze(args):
    steps, reads = {}, {}
    for i, event in events(args.trace):
        key = (str(event.get("pid")), str(event.get("tid")))
        if (args.pid and key[0] != args.pid) or (args.tid and key[1] != args.tid):
            continue
        name = event["name"]
        match = re.fullmatch(r"ProfilerStep#(\d+)", name)
        if match:
            if "pid" not in event or "tid" not in event:
                raise ValueError("缺少训练线程标识")
            steps.setdefault(key, []).append((*span(event), int(match[1])))
        elif "enumerate(DataLoader)" in name or ("DataLoader" in name and "__next__" in name):
            reads.setdefault(key, []).append((*span(event), i))
    if len(steps) != 1:
        raise ValueError(f"需要唯一的训练线程，请指定 --pid 与 --tid，可见 {list(steps)[:12]}")
    thread, bins = next(iter(steps.items()))
    bins.sort()
    if len({x[2] for x in bins}) != len(bins) or any(a[1] > b[0] for a, b in zip(bins, bins[1:])):
        raise ValueError("步号重复或窗口重叠，先区分重启与采集区段")
    ends = [b[1] for b in bins]
    chunks = [[] for _ in bins]
    for a, b, source in reads.get(thread, []):
        j = bisect_right(ends, a)
        while j < len(bins) and bins[j][0] < b:
            lo, hi = max(a, bins[j][0]), min(b, bins[j][1])
            if hi > lo:
                chunks[j].append((lo, hi, source))
            j += 1
    rows = []
    for (a, b, step), intervals in zip(bins, chunks):
        if b <= a:
            raise ValueError("步窗口长度无效")
        duration = union_us((lo, hi) for lo, hi, _ in intervals) if intervals else None
        rows.append(dict(step=step, host_next_us=duration, step_us=b-a,
                         event_indices=[n for _, _, n in intervals]))
    ranked = sorted((r for r in rows if r["host_next_us"] is not None),
                    key=lambda r: r["host_next_us"], reverse=True)
    details = [f"Step {r['step']}　取数 {r['host_next_us']:g} µs，占主机步窗 "
               f"{100*r['host_next_us']/r['step_us']:.1f}%，事件 {r['event_indices'][:6]}" for r in ranked[:8]]
    return dict(summary=f"{len(rows)} 个窗口中 {len(ranked)} 个有取数记录。缺少标记不能视为零等待。",
                details=details, thread=thread, steps=rows, longest=ranked[0] if ranked else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--pid")
    parser.add_argument("--tid")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-step-analysis/loader/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, EOFError, zlib.error, OverflowError, DecimalException, RecursionError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
