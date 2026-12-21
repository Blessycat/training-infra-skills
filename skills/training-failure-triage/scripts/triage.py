"""多进程训练故障排查。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import re
from datetime import datetime, timezone


PATTERNS = [
    ("oom", r"\bout of memory\b|OutOfMemoryError|\boom[- ]kill(?:ed)?\b|CUDNN_STATUS_ALLOC_FAILED"),
    ("device", r"illegal memory access|device.side assert|device lost|uncorrectable ECC"),
    ("numeric", r"\b(?:loss|grad_norm)\s*[:=]\s*[+-]?(?:nan|inf)\b|found non[- ]finite"),
    ("input", r"FileNotFoundError|data.?loader worker.*(?:killed|exited)|input/output error|no space left"),
    ("collective", r"(?:nccl|hccl|watchdog|collective|worknccL).*(?:timed? ?out|timeout|error|failed)"
                   r"|(?:timed? ?out|timeout).*(?:nccl|hccl|allreduce|collective)"),
    ("exit", r"SIG(?:KILL|ABRT|SEGV)\b|childfailederror|exit(?:ed with exit)? ?code[:= ]+\-?[1-9]\d*\b"),
]
PATTERNS = [(name, re.compile(pattern, re.I)) for name, pattern in PATTERNS]
STAMP = re.compile(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d:\d\d(?:[.,]\d+)?(?:Z|[+-]\d\d:?\d\d)")
RANK = re.compile(r"^\s*\[rank\s*(\d+)\]", re.I)


def timestamp(line):
    found = STAMP.search(line)
    if not found:
        return None
    dt = datetime.fromisoformat(found[0].replace("Z", "+00:00").replace(",", "."))
    return dt.astimezone(timezone.utc).isoformat(timespec="microseconds")


def scan(path, rank):
    first, counts = {}, {}
    last, backward, lines = None, False, 0
    with path.open(encoding="utf-8", errors="replace") as source:
        for number, line in enumerate(source, 1):
            if line.strip():
                lines += 1
            label = RANK.search(line)
            if label and int(label[1]) != rank:
                raise ValueError(f"Rank {rank} 文件第 {number} 行属于其他进程")
            kind = next((key for key, pattern in PATTERNS if pattern.search(line)), None)
            if kind is None:
                continue
            stamp = timestamp(line)
            if stamp and last and stamp < last:
                backward = True
            last = stamp or last
            counts[kind] = counts.get(kind, 0) + 1
            first.setdefault(kind, dict(rank=rank, kind=kind, line=number, time=stamp))
    return dict(rank=rank, first=list(first.values()), counts=counts, backward=backward, empty=not lines)


def analyze(args):
    if not 1 <= args.world_size <= 1000000:
        raise ValueError("world-size 不在支持范围内")
    logs, used = {}, set()
    for item in args.logs:
        rank, sep, path = item.partition("=")
        if not sep or not rank.isdecimal() or not path:
            raise ValueError("日志需要 RANK=PATH")
        rank, file = int(rank), Path(path).resolve()
        if rank >= args.world_size or rank in logs or file in used:
            raise ValueError("Rank 越界、重复或多个进程共用了同一文件")
        used.add(file)
        logs[rank] = scan(file, rank)
    missing = [i for i in range(args.world_size) if i not in logs or logs[i]["empty"]]
    events = [e for item in logs.values() for e in item["first"]]
    problems, details = [], []
    if missing:
        problems.append(f"缺失或空日志的 Rank 共 {len(missing)} 个，前 20 个为 {missing[:20]}")
    if not args.clocks_aligned:
        problems.append("未确认跨机时钟对齐")
    if any(e["time"] is None for e in events) or any(s["backward"] for s in logs.values()):
        problems.append("异常时间缺失或倒退")
    first = None
    if events and not problems:
        events.sort(key=lambda e: e["time"])
        if len(events) > 1 and events[0]["time"] == events[1]["time"]:
            problems.append("多个最早事件时间相同")
        else:
            first = events[0]
    for e in events:
        details.append(f"Rank {e['rank']} 第 {e['line']} 行　{e['kind']}　{e['time'] or '时间未知'}")
    summary = (f"最早可见异常为 Rank {first['rank']} 的 {first['kind']}。仍需核对现场。" if first else
               "只能分别列出各进程的异常。" if events else "未匹配到已知特征，仍需核对作业退出状态。")
    return dict(summary=summary, details=problems + details, first_observed=first, missing_ranks=missing,
                limitations=problems, by_rank=list(logs.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("logs", nargs="+", help="RANK=PATH，同一次启动")
    parser.add_argument("--world-size", required=True, type=int)
    parser.add_argument("--clocks-aligned", action="store_true")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-failure-triage/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
