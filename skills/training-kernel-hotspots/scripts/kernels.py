"""多流 Kernel 热点与重叠。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import math
import gzip
import zlib
from decimal import Decimal, DecimalException
from trace_stream import Reader
from collections import Counter, defaultdict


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
    if args.window_us:
        start, stop = args.window_us
        if not all(map(math.isfinite, (start, stop))) or start >= stop:
            raise ValueError("窗口需要有效的起止时间")
    edges, intervals, streams, sources = [], defaultdict(list), defaultdict(set), {}
    for index, e in events(args.trace):
        fields = e.get("args")
        if e.get("cat") != "kernel" or not isinstance(fields, dict):
            continue
        if str(fields.get("device")) != str(args.device):
            continue
        a, b = span(e)
        if args.window_us:
            a, b = max(start, a), min(stop, b)
        if a >= b:
            continue
        name = e["name"]
        edges.extend([(a, name, 1), (b, name, -1)])
        intervals[name].append((a, b))
        streams[name].add(str(fields.get("stream", e.get("tid", "?"))))
        sources.setdefault(name, index)
    if not edges:
        raise ValueError("该设备与窗口无可识别内核，不能用主机时间替代")
    live, exclusive = Counter(), Counter()
    shared, last = 0, None
    for t, name, delta in sorted(edges):
        if last is not None and t > last:
            if len(live) == 1:
                exclusive[next(iter(live))] += t - last
            elif len(live) > 1:
                shared += t - last
        live[name] += delta
        if not live[name]:
            del live[name]
        last = t
    rows = [dict(name=k, calls=len(v), sum_us=sum(b-a for a, b in v), union_us=union_us(v),
                 exclusive_us=exclusive[k], streams=sorted(streams[k]), first_event=sources[k])
            for k, v in intervals.items()]
    rows.sort(key=lambda r: (-r["exclusive_us"], -r["sum_us"], r["name"]))
    busy = shared + sum(exclusive.values())
    details = [f"{r['name'][:120]!r}　{r['calls']} 次，累计 {r['sum_us']:g}，并集 {r['union_us']:g}，"
               f"独占 {r['exclusive_us']:g} µs，首个事件 {r['first_event']}" for r in rows[:12]]
    return dict(summary=f"可见内核覆盖 {busy:g} µs，不同名称共享 {shared:g} µs。",
                details=details, covered_us=busy, shared_us=shared, kernels=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("trace", type=Path)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--window-us", type=float, nargs=2)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-kernel-hotspots/v1"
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
