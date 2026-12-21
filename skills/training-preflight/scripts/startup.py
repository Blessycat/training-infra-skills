"""提交到首次更新耗时拆解。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
from datetime import datetime
import csv


MARKS = ("Submit", "Eligible", "Start", "WorkersReady", "FirstBatch", "FirstUpdate", "End")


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
    if args.devices is not None and args.devices < 1:
        raise ValueError("devices 必须为正")
    with args.timeline.open(encoding="utf-8-sig", newline="") as f:
        header = f.readline()
        f.seek(0)
        rows = [r for _, r in table(f, delimiter="|" if "|" in header else ",")
                if r.get("JobIDRaw") == args.job]
    if len(rows) != 1:
        raise ValueError("没有找到唯一的 JobIDRaw，先按重试编号拆分")
    times = {}
    for k in MARKS:
        value = (rows[0].get(k) or "").strip()
        if value and value.lower() not in {"unknown", "none", "n/a", "invalid"}:
            if "T" not in value and " " not in value:
                raise ValueError(f"{k} 需要日期和时刻")
            times[k] = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if "Submit" not in times or len({v.tzinfo is None for v in times.values()}) != 1:
        raise ValueError("缺少 Submit 或时区基准混用")
    milestones = list(times)
    segments = []
    for left, right in zip(milestones, milestones[1:]):
        delta = (times[right] - times[left]).total_seconds()
        if delta < 0:
            raise ValueError(f"时序倒退 {left} → {right}")
        if left != "FirstUpdate":
            segments.append({"from": left, "to": right, "seconds": delta})
    stop = times.get("FirstUpdate", times.get("End"))
    cost = (stop - times["Start"]).total_seconds() * args.devices / 3600 if stop and "Start" in times and args.devices else None
    queue = ((times["Start"] - times["Eligible"]).total_seconds()
             if "Eligible" in times and "Start" in times else None)
    reached = "FirstUpdate" in times
    details = [f"{r['from']} → {r['to']}　{r['seconds']:g} 秒" for r in segments]
    if cost is not None:
        details.append(f"已分配设备至{'首次更新' if reached else '结束'}　{cost:.4f} 卡时")
    if queue is None:
        details.append("缺少 Eligible 或 Start，不能分离资源排队时间")
    return dict(summary="已记录首次更新。" if reached else "首次更新未记录，不能确认已经开始训练。",
                start=times["Start"].isoformat() if "Start" in times else None, reached_update=reached, segments=segments, details=details, queue_s=queue, device_hours=cost,
                longest=max(segments, key=lambda r: r["seconds"], default=None))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("timeline", type=Path)
    parser.add_argument("--job", required=True)
    parser.add_argument("--devices", type=int, required=True)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-preflight/startup/v1"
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
