"""Analyze input, kernel hotspots and communication in the same torch.profiler time window."""
import argparse
from bisect import bisect_right
from collections import defaultdict
from decimal import DecimalException
import gzip
import json
import math
from pathlib import Path
import re
import zlib

import kernels
from loader import events, span, union_us

STEP = re.compile(r"ProfilerStep#(\d+)")
COMM = re.compile("nccl|rccl|hccl|msccl", re.I)
CATEGORIES = {"kernel", "gpu_memcpy", "gpu_memset", "memcpy", "memset"}


def choose(path):
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError("采集路径不存在")
    candidates = []
    for entry in path.rglob("*"):
        name = entry.name.lower().removesuffix(".gz")
        if not name.endswith(".json") or entry.is_symlink() or not entry.is_file():
            continue
        with (gzip.open if entry.suffix == ".gz" else open)(entry, "rb") as stream:
            prefix = stream.read(131072).lstrip()
        if b'"traceEvents"' in prefix or (prefix.startswith(b"[") and b'"ph"' in prefix) or name.endswith(".pt.trace.json"):
            candidates.append(entry)
    if len(candidates) != 1:
        raise ValueError(f"找到 {len(candidates)} 个 Trace，请传入单个文件。{[str(p) for p in sorted(candidates)[:12]]}")
    return candidates[0]


def device(event):
    attrs = event.get("args")
    if not isinstance(attrs, dict):
        return None
    value = attrs.get("device", attrs.get("Device Id"))
    return str(value) if value is not None else None


def discover(source, args):
    markers, devices, unassigned = defaultdict(list), set(), 0
    lo, hi = math.inf, -math.inf
    for index, event in events(source):
        category, name = event.get("cat"), event["name"]
        mark = STEP.fullmatch(name)
        if category in CATEGORIES:
            dev = device(event)
            if dev is not None:
                devices.add(dev)
            else:
                unassigned += 1
        if mark or category in CATEGORIES or "DataLoader" in name or category == "cpu_op":
            a, b = span(event)
            lo, hi = min(lo, a), max(hi, b)
        if not mark:
            continue
        key = (str(event.get("pid")), str(event.get("tid")))
        if (args.pid and key[0] != args.pid) or (args.tid and key[1] != args.tid):
            continue
        if "pid" not in event or "tid" not in event:
            raise ValueError("ProfilerStep 缺少 pid/tid")
        markers[key].append((a, b, int(mark[1]), index))
    if args.device is not None and args.device not in devices:
        raise ValueError(f"找不到指定设备，可见设备 {sorted(devices)}")
    if len(devices) > 1 and args.device is None:
        raise ValueError(f"请用 --device 选择一个设备，可见设备 {sorted(devices)}")
    selected = args.device if args.device is not None else next(iter(devices), None)
    if len(markers) > 1:
        raise ValueError(f"请用 --pid 和 --tid 选择训练线程，可见 {list(markers)[:12]}")
    thread = next(iter(markers), None)
    if not thread and (args.pid or args.tid):
        raise ValueError("指定线程没有 ProfilerStep 标记")
    if args.window_us:
        start, end = args.window_us
        if not math.isfinite(start) or not math.isfinite(end) or end <= start or start < lo or end > hi:
            raise ValueError("指定时间窗超出可见事件范围或长度无效")
        windows = [(start, end, None, None)]
    elif thread:
        windows = sorted(markers[thread])
        if len({r[2] for r in windows}) != len(windows) or any(x[1] > y[0] for x, y in zip(windows, windows[1:])):
            raise ValueError("ProfilerStep 重复或重叠，指定单次采集或 --window-us")
        if args.step is not None:
            windows = [r for r in windows if r[2] == args.step]
    elif args.step is not None:
        raise ValueError("未采集 ProfilerStep，不能按步号筛选")
    else:
        windows = [(lo, hi, None, None)]
    if not windows or any(end <= start for start, end, _, _ in windows):
        raise ValueError("没有有效窗口，请核实步号或采集范围")
    return windows, thread, selected, unassigned


def process_window(window, spans, visible, top):
    a, b, step, marker = window
    kinds, intervals, streams = defaultdict(list), defaultdict(list), defaultdict(set)
    edges, sources, read_indices = [], {}, []
    for start, end, kind, name, stream, index in spans:
        kinds[kind].append((start, end))
        if kind == "loader":
            read_indices.append(index)
        if kind in ("communication", "other_kernel"):
            edges.extend([(start, name, 1), (end, name, -1)])
            intervals[name].append((start, end))
            streams[name].add(stream)
            sources.setdefault(name, index)
    data, comm, other, copy = (kinds[k] for k in ("loader", "communication", "other_kernel", "copy"))
    busy = comm + other + copy
    load = union_us(data) if data else None
    row = dict(step=step, marker_index=marker, start_us=a, end_us=b, window_us=b-a,
               host_next_us=load, loader_indices=read_indices[:20], device=None, host_next_without_device_us=None)
    if not visible:
        return row
    coverage, communication, compute = union_us(busy), union_us(comm), union_us(other)
    union_kernel = union_us(comm + other)
    overlap = max(0, communication + compute - union_kernel)
    if load is not None:
        row["host_next_without_device_us"] = max(0, union_us(data + busy) - coverage)
    summary = kernels.summarize(edges, intervals, streams, sources)
    row["device"] = dict(covered_us=coverage, uncovered_us=max(0, b-a-coverage),
                         communication_us=communication, other_kernel_us=compute, copy_set_us=union_us(copy),
                         comm_other_overlap_us=overlap, comm_without_other_kernel_us=max(0, communication-overlap),
                         kernel_shared_us=summary["shared_us"], hot=summary["kernels"][:top])
    return row


def analyze(args):
    if not 1 <= args.top <= 100:
        raise ValueError("--top 在 1 到 100 之间")
    source = choose(args.trace)
    windows, thread, selected, unassigned = discover(source, args)
    chunks, ends = [[] for _ in windows], [w[1] for w in windows]
    for index, event in events(source):
        category, name = event.get("cat"), event["name"]
        if category in CATEGORIES and selected is not None and device(event) == selected:
            kind = ("communication" if COMM.search(name) else "other_kernel") if category == "kernel" else "copy"
            stream = str(event["args"].get("stream", event.get("tid", "?")))
        elif (thread and (str(event.get("pid")), str(event.get("tid"))) == thread and
              ("enumerate(DataLoader)" in name or ("DataLoader" in name and "__next__" in name))):
            kind, stream = "loader", None
        else:
            continue
        a, b = span(event)
        j = bisect_right(ends, a)
        while j < len(windows) and windows[j][0] < b:
            start, end = max(a, windows[j][0]), min(b, ends[j])
            if end > start:
                chunks[j].append((start, end, kind, name, stream, index))
            j += 1
    rows = [process_window(win, spans, selected is not None, args.top) for win, spans in zip(windows, chunks)]
    warnings = ["主机窗口按墙钟裁切，未覆盖区间不等于硬件空闲或可节省时间。"]
    if unassigned:
        warnings.append(f"{unassigned} 条设备事件缺少设备标识，已排除")
    if selected is None:
        warnings.append("未见带设备号的 Kernel 或内存事件，仅报告主机时间")
    else:
        warnings.append("通信按 NCCL、RCCL、HCCL、MSCCL 名称识别，其他内核不一定都是计算")
    if not thread:
        warnings.append("没有 ProfilerStep，报告事件时间范围，无法归属训练线程的取数时间")
    details = []
    for row in rows[:20]:
        step = row["step"]
        prefix = f"Step {step}" if step is not None else "时间窗"
        note = f"{prefix}　{row['window_us']:.2f} µs，取数 {row['host_next_us'] if row['host_next_us'] is not None else '未记录'}"
        d = row["device"]
        if d:
            note += f"，设备覆盖 {d['covered_us']:.2f}，通信与其他内核重叠 {d['comm_other_overlap_us']:.2f} µs"
            if row["host_next_without_device_us"] is not None:
                note += f"，取数期间未记录设备事件 {row['host_next_without_device_us']:.2f} µs"
        details.append(note)
        if d:
            for hot in d["hot"][:3]:
                details.append(f"  {hot['name'][:108]!r}　独占 {hot['exclusive_us']:.2f} µs，首个事件 {hot['first_event']}")
    if len(rows) > 20:
        details.append("其余窗口可用 --json 查看")
    return dict(schema="training-step-analysis/v1", summary=f"{source}　{len(rows)} 个时间窗，单位 µs",
                source=str(source), thread=thread, device=selected, windows=rows, details=details, warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("trace", type=Path)
    for field in ("pid", "tid", "device"):
        parser.add_argument("--" + field)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--step", type=int)
    selector.add_argument("--window-us", nargs=2, type=float)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    try:
        result = analyze(args)
        if args.json:
            print(json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
        else:
            print("\n".join([result["summary"], *result["details"], *result["warnings"]]))
    except (ValueError, OSError, EOFError, zlib.error, OverflowError, DecimalException, RecursionError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
