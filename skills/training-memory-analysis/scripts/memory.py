"""CUDA 分配器快照核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError(f"字段重复 {key!r}")
        data[key] = value
    return data


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数")
    return value


STATES = ("active_allocated", "active_awaiting_free", "inactive")


def measure(path, device, data=None):
    if data is None:
        data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    segments = data.get("segments") if isinstance(data, dict) else data
    if not isinstance(segments, list):
        raise ValueError("需要 segments 数组")
    totals = dict.fromkeys(STATES, 0)
    totals.update(reserved=0, inactive_whole=0, inactive_mixed=0, largest_inactive=0)
    for index, seg in enumerate(segments):
        if not isinstance(seg, dict) or "device" not in seg:
            raise ValueError("段缺少 device")
        if integer(seg["device"], "device") != device:
            continue
        length = integer(seg.get("total_size"), "total_size", 1)
        blocks = seg.get("blocks")
        if not isinstance(blocks, list) or not blocks:
            raise ValueError(f"段 {index} 没有块明细")
        observed, idle = 0, 0
        for block in blocks:
            if not isinstance(block, dict) or block.get("state") not in STATES:
                raise ValueError(f"段 {index} 包含未知状态")
            n = integer(block.get("size"), "block size", 1)
            totals[block["state"]] += n
            observed += n
            if block["state"] == "inactive":
                idle += n
                totals["largest_inactive"] = max(totals["largest_inactive"], n)
        if observed != length:
            raise ValueError(f"段 {index} 块字节和与 total_size 不符")
        totals["reserved"] += length
        totals["inactive_whole" if idle == length else "inactive_mixed"] += idle
    if not totals["reserved"]:
        raise ValueError("目标设备没有可核对的段")
    return totals


def analyze(args):
    before = measure(args.snapshot, args.device)
    after = measure(args.after, args.device) if args.after else None
    delta = {k: after[k] - v for k, v in before.items()} if after else None
    labels = {"reserved": "分配器保留", "active_allocated": "活跃", "active_awaiting_free": "等待释放",
              "inactive": "全部空闲", "inactive_whole": "整段空闲", "inactive_mixed": "活跃段内空闲",
              "largest_inactive": "最大单个空闲块"}
    details = [f"{title}　{before[k]:,}" + (f" → {after[k]:,}，变化 {delta[k]:+,}" if after else "")
               for k, title in labels.items()]
    return dict(summary=f"设备 {args.device} 的分配器记录，单位为字节。", details=details, before=before,
                after=after, delta=delta)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--device", required=True, type=int)
    parser.add_argument("--after", type=Path)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-memory-analysis/v1"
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
