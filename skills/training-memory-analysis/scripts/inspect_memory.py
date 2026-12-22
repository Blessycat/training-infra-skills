"""Inspect per-step device memory, allocation failures and supported allocator snapshots offline."""
import argparse
from collections import Counter
from pathlib import Path
import re
import zlib

import native_logs as logs
import plain_data
from memory import integer, measure


def stack(frames):
    """Keep call sites without absolute user or build paths."""
    if not isinstance(frames, list):
        return ()
    return tuple(f"{Path(str(f.get('filename', '?'))).name}:{f.get('line', '?')}:{str(f.get('name', '?'))[:120]}"
                 for f in frames[:10] if isinstance(f, dict))


def history(data, device, active):
    traces = data.get("device_traces", []) if isinstance(data, dict) else []
    if not isinstance(traces, list):
        raise ValueError("device_traces 应按设备排列")
    events = traces[device] if device < len(traces) else []
    if not isinstance(events, list) or any(not isinstance(e, dict) for e in events):
        raise ValueError("目标设备的事件结构不完整")
    counts = Counter(e.get("action", "unknown") for e in events)
    ooms = []
    for index, e in enumerate(events):
        if e.get("action") == "oom":
            free = e.get("device_free")
            ooms.append(dict(index=index, requested_bytes=integer(e.get("size"), "size"),
                             device_free_bytes=integer(free, "device_free") if free is not None else None,
                             frames=stack(e.get("frames"))))
    # Anchor live+awaiting bytes at the snapshot. A rolling history need not begin at zero.
    peak = None
    if events and active is not None and events[-1].get("action") == "snapshot":
        live = sum(active.values())
        high, at = live, len(events)-1
        for index in range(len(events)-1, -1, -1):
            e = events[index]
            action = e.get("action")
            if action in {"segment_alloc", "segment_free", "segment_map", "segment_unmap",
                          "free_requested", "oom", "snapshot"}:
                continue
            addr, size = e.get("addr"), e.get("size")
            if type(addr) is not int or type(size) is not int or addr < 0 or size <= 0:
                break
            if action == "alloc" and active.get(addr) == size:
                live -= active.pop(addr)
            elif action == "free_completed" and addr not in active:
                active[addr] = size
                live += size
            else:
                break
            if live > high:
                high, at = live, index-1
        else:
            peak = dict(bytes=high, after_event_index=at if at >= 0 else None)
    return dict(counts=counts, oom=ooms, retained_window_active_peak=peak)


def summarize(data, device, limit):
    segments = data["segments"] if isinstance(data, dict) else data
    sites, active, sizes, missing = Counter(), {}, Counter(), 0
    for seg in segments:
        if seg["device"] != device:
            continue
        addr = seg.get("address")
        for block in seg["blocks"]:
            size = block["size"]
            start = block.get("address", addr)
            if block["state"] != "inactive":
                frames = stack(block.get("frames"))
                if frames:
                    sites[(frames, block["state"])] += size
                    sizes[(frames, block["state"])] += 1
                else:
                    missing += size
                if active is not None:
                    if type(start) is not int or start in active:
                        active = None
                    else:
                        active[start] = size
            addr = start + size if type(start) is int else None
    top = [dict(frames=k[0], state=k[1], bytes=total, blocks=sizes[k]) for k, total in sites.most_common(limit)]
    return dict(active_sites=top, active_bytes_without_frames=missing, history=history(data, device, active))


SIZE = r"(\d+(?:\.\d+)?)\s*([KMGT]?i?B)\b"
REQUEST = re.compile(r"(?:tried|trying|failed) to allocate\s+" + SIZE, re.I)
FREE = re.compile(SIZE + r"\s+(?:is\s+)?free\b", re.I)
GPU = re.compile(r"(?:GPU|NPU|device)\s*[:#]?\s*(\d+)", re.I)
OOM = re.compile(r"\bout of memory\b|OutOfMemoryError|CUDNN_STATUS_ALLOC_FAILED|\bOOM\b", re.I)


def byte_count(found):
    if not found:
        return None
    unit = found[2].upper()
    power = "BKMGT".index(unit[0])
    return round(float(found[1]) * (1024 if "I" in unit else 1000)**power)


def scan(path, device, args):
    matches, streams = [], {}
    for src in logs.log_files(path):
        for meta, line in logs.lines(src, args.field):
            if args.rank is not None and meta["rank"] != args.rank:
                continue
            if args.attempt is not None and meta["attempt"] != args.attempt:
                continue
            gpu = GPU.search(line)
            dev = int(gpu[1]) if gpu else None
            if device is not None and dev is not None and dev != device:
                continue
            # A log value may measure reserved, active or board memory. Do not mix it
            # with the allocator snapshot or infer a device from a process number.
            if (args.field or "gib" in line.lower()) and not OOM.search(line):
                row = logs.metric_line(meta, line)
                if not row or row.get("phase") in ("eval", "validation") or "memory_gib" not in row:
                    continue
                value = row["memory_gib"]
                if not logs.finite(value) or value < 0:
                    raise ValueError(f"{logs.where(row)} 显存读数需要非负有限数")
                key = (str(src), row["rank"], row["local_rank"], row["attempt"], dev)
                point = dict(step=row["step"], line=row["line"], gib=value)
                stream = streams.setdefault(key, dict(file=str(src), rank=row["rank"], device=dev,
                                            local_rank=row["local_rank"], attempt=row["attempt"], count=0,
                                            first=point, highest=point))
                if stream["count"] and row["step"] <= stream["last"]["step"]:
                    raise ValueError("显存指标步号重复或回退，请区分进程、重试、阶段和记录频率")
                if value > stream["highest"]["gib"]:
                    stream["highest"] = point
                stream["last"] = point
                stream["count"] += 1
                continue
            if not OOM.search(line):
                continue
            meta.pop("projection", None)
            request = REQUEST.search(line)
            free = FREE.search(line)
            matches.append(dict(meta, device=int(gpu[1]) if gpu else None,
                                requested_bytes=byte_count(request), free_bytes=byte_count(free)))
    return matches, list(streams.values())


def candidate(path):
    name = path.name.lower().removesuffix(".gz")
    return name.endswith((".pickle", ".pkl")) or (name.endswith(".json") and
                                                   ("memory" in name or "snapshot" in name))


def resolve(path):
    if not path.is_dir():
        name = path.name.lower().removesuffix(".gz")
        return None if name.endswith((".log", ".out", ".err", ".txt", ".jsonl", ".ndjson", ".csv", ".tsv", "stdout", "stderr")) else path
    choices = logs.files(path, candidate)
    if len(choices) > 1:
        raise ValueError(f"多个快照，请指定文件。{[str(p) for p in choices[:10]]}")
    return choices[0] if choices else None


def snapshot(path, device, args):
    data = plain_data.read(path, args.max_mib)
    segments = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(segments, list) or not all(isinstance(s, dict) for s in segments):
        raise ValueError("需要 PyTorch 分配器快照中的 segments")
    devices = {integer(s.get("device"), "device") for s in segments}
    traces = data.get("device_traces") if isinstance(data, dict) else None
    history_devices = {i for i, items in enumerate(traces) if items} if isinstance(traces, list) else set()
    if device is None:
        devices_found = devices | history_devices
        if len(devices_found) != 1:
            raise ValueError(f"请用 --device 指定一个设备，可见 {sorted(devices_found)}")
        device = next(iter(devices_found))
    if device not in devices and device in history_devices:
        return dict(source=str(path), device=device, totals=None, active_sites=[], active_bytes_without_frames=None,
                    history=history(data, device, None))
    totals = measure(path, device, data)
    return dict(source=str(path), device=device, totals=totals, **summarize(data, device, args.top))


def analyze(args):
    if not 1 <= args.top <= 100 or args.device is not None and args.device < 0:
        raise ValueError("--top 在 1 到 100 之间，设备号为非负整数")
    source = resolve(args.source)
    log = args.log if source else args.source
    if not source and (args.after or args.log):
        raise ValueError("比较和补充日志需要主快照")
    before = snapshot(source, args.device, args) if source else None
    device = before["device"] if before else args.device
    after = snapshot(args.after, device, args) if args.after else None
    if not log and (args.field or args.attempt is not None or args.rank is not None):
        raise ValueError("日志字段、Rank 或重试选项需要原始日志")
    reports, series = scan(log, device, args) if log else ([], [])
    details, warnings, delta = [], [], None
    if reports:
        for item in reports[:args.top]:
            details.append(f"{logs.where(item)}　Rank {item['rank']}，设备 {item['device']}，"
                           f"请求 {item['requested_bytes']}，报告空闲 {item['free_bytes']} 字节")
        warnings.append("报错中的容量为日志显示值，未知设备与其他进程的记录不能直接归入当前快照")
    if series:
        for series_item in series[:args.top]:
            high = series_item["highest"]
            details.append(f"{series_item['file']}:{high['line']}　Rank {series_item['rank']}，"
                           f"记录 {series_item['count']} 次，最大观测值 {high['gib']:.4g} GiB 在 step {high['step']}")
        warnings.append("日志最大值仅覆盖打印时刻。先从打印点确认统计对象、重置时机和进程范围，设备未知时单列")
    if not before and not reports and not series:
        raise ValueError("未发现分配器快照、显存耗尽记录或已标注单位的逐步显存读数")
    if before:
        if log and not reports:
            warnings.append("补充日志未匹配到对应的 OOM 报错")
        labels = {"reserved": "分配器保留", "active_allocated": "活跃", "active_awaiting_free": "等待释放",
                  "inactive": "全部空闲", "inactive_whole": "整段空闲", "inactive_mixed": "活跃段内空闲",
                  "largest_inactive": "最大单个空闲块"}
        if after and before["totals"] and after["totals"]:
            delta = {k: after["totals"][k] - v for k, v in before["totals"].items()}
        if before["totals"]:
            for key, label in labels.items():
                details.append(f"{label} {before['totals'][key]:,}" + (f"　变化 {delta[key]:+,}" if delta else ""))
        for record in (before, after):
            if record is None:
                continue
            if record["totals"] is None:
                warnings.append(f"{record['source']} 只有历史记录，无法核对保留段和活跃字节")
            else:
                details.append(f"{record['source']}　无分配栈的活跃字节 {record['active_bytes_without_frames']:,}")
            for site in record["active_sites"]:
                details.append(f"{site['bytes']:,} 字节　{site['state']}　{' ← '.join(site['frames'][:3])}")
            for item in record["history"]["oom"][-args.top:]:
                details.append(f"OOM 事件 {item['index']}　请求 {item['requested_bytes']}，可用 {item['device_free_bytes']}")
            peak = record["history"]["retained_window_active_peak"]
            if peak:
                details.append(f"可见历史的活跃和待释放峰值 {peak['bytes']:,} 字节")
            else:
                warnings.append("缺少可逆的完整分配记录，保留当前快照数值，不估算历史峰值")
        warnings.append("分配器不覆盖进程外或绕过分配器的分配。空闲块和两次差值无法单独证明碎片或泄漏")
    return dict(schema="training-memory-analysis/report/v1", summary=f"显存分析　OOM 记录 {len(reports)} 条，逐步读数 {len(series)} 组，快照单位为字节",
                observed_memory=series,
                details=details, warnings=warnings, oom_logs=reports, before=before, after=after, delta=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("source", type=Path, help="快照、快照目录或 OOM 日志")
    parser.add_argument("--device", type=int)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--log", type=Path)
    parser.add_argument("--top", type=int, default=8)
    parser.add_argument("--max-mib", type=int, default=1024, help="解压后单个快照上限")
    parser.add_argument("--json", action="store_true")
    logs.add_fields(parser, targets={"memory_gib", "memory_mib", "memory_bytes", "phase"})
    parser.add_argument("--attempt", type=int)
    parser.add_argument("--rank", type=int)
    args = parser.parse_args()
    try:
        logs.report(analyze(args), args.json)
    except (ValueError, OSError, OverflowError, RecursionError, TypeError, EOFError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
