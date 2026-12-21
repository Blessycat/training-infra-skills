"""多步快慢 Rank 排查。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import csv
import math


COLUMNS = ("Computing", "Communication(Not Overlapped)", "Free")


def read_csv(path):
    rows, devices = {}, set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        table = csv.DictReader(stream)
        fields = table.fieldnames or []
        if not {*COLUMNS, "Step", "Stage"} <= set(fields) or len(fields) != len(set(fields)):
            raise ValueError("检查 step_trace_time.csv 表头，时间单位为微秒")
        try:
            for i, row in enumerate(table, 2):
                if None in row or None in row.values():
                    raise ValueError(f"第 {i} 行列数不匹配")
                step = int(row["Step"])
                devices.add(row.get("Device_id", "").strip())
                if step in rows or step < 0 or len(devices) > 1:
                    raise ValueError(f"第 {i} 行 Step 重复、无效或混合设备")
                times = [float(row[c]) for c in COLUMNS]
                stage, bubble = float(row["Stage"]), float(row.get("Bubble", 0))
                if (any(not math.isfinite(t) or t < 0 for t in times + [stage, bubble])
                        or not math.isfinite(sum(times)) or stage <= 0 or abs(sum(times) - stage - bubble) > 3):
                    raise ValueError(f"第 {i} 行整步时间不一致")
                rows[step] = times
        except csv.Error as exc:
            raise ValueError("无法读取整步表") from exc
    if not rows:
        raise ValueError("整步表为空")
    return rows


def peer_medians(values):
    """All leave-one-out medians with one sort. Ties retain their original positions."""
    n = len(values)
    if n < 3:
        raise ValueError("参照组需要至少三个观测")
    ordered = sorted((value, rank) for rank, value in values.items())
    lo, hi = (n - 2) // 2, (n - 1) // 2
    result = {}
    for position, (_, rank) in enumerate(ordered):
        left = ordered[lo + int(position <= lo)][0]
        right = ordered[hi + int(position <= hi)][0]
        result[rank] = left + (right - left) / 2
    return result


def analyze(args):
    ranks = [int(v) for v in args.ranks.split(",")]
    if min(ranks) < 0 or len(set(ranks)) != len(ranks) or len(ranks) < 3:
        raise ValueError("至少给出 3 个不同的全局 Rank")
    if args.min_steps < 2 or not 0 < args.min_extra_us < math.inf:
        raise ValueError("重复至少两步，时间阈值必须为正有限数")
    exports, paths = {}, set()
    for spec in args.exports:
        key, sep, name = spec.partition("=")
        rank, path = int(key), Path(name).resolve()
        if not sep or rank not in ranks or rank in exports or path in paths:
            raise ValueError("核对 Rank 对应的文件，同一文件不能重复使用")
        paths.add(path)
        exports[rank] = read_csv(path)
    complete, skipped, deltas, hits = [], [], [], {}
    for step in sorted(set().union(*exports.values())):
        missing = sorted(r for r in ranks if step not in exports.get(r, {}))
        if missing:
            skipped.append(dict(step=step, missing=missing))
            continue
        complete.append(step)
        reference = [peer_medians({r: exports[r][step][i] for r in ranks}) for i in range(len(COLUMNS))]
        for rank in sorted(ranks):
            current = exports[rank][step]
            comp, comm, free = [v - ref[rank] for v, ref in zip(current, reference)]
            deltas.append(dict(rank=rank, step=step, compute_us=comp, exposed_us=comm, free_us=free))
            if comp >= args.min_extra_us:
                hits.setdefault((rank, "compute"), []).append(step)
            if free >= args.min_extra_us and comp < 0 and comm < 0:
                hits.setdefault((rank, "late_arrival_candidate"), []).append(step)
    repeated = [dict(rank=r, signal=k, steps=s) for (r, k), s in hits.items() if len(s) >= args.min_steps]
    notes = [f"Rank {e['rank']}　{e['signal']}　Step {e['steps']}" for e in repeated]
    notes.extend(f"Step {e['step']} 缺 Rank {e['missing']}" for e in skipped)
    if len(complete) < args.min_steps:
        notes.append("完整步不足，无法判断反复性")
    return dict(summary=f"完整步 {len(complete)} 个，跳过 {len(skipped)} 个，重复信号 {len(repeated)} 项",
                details=notes, ranks=ranks, complete=complete, skipped=skipped, deltas=deltas,
                min_extra_us=args.min_extra_us, min_steps=args.min_steps, repeated=repeated)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("exports", nargs="+", metavar="RANK=CSV")
    parser.add_argument("--ranks", required=True)
    parser.add_argument("--min-extra-us", required=True, type=float)
    parser.add_argument("--min-steps", required=True, type=int)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-rank-skew/v1"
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
