"""NCCL 通信基线对照。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import math
import re


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("JSON 字段重复")
        data[key] = value
    return data


def read_object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=unique)
    if not isinstance(data, dict):
        raise ValueError("需要 JSON 对象")
    return data


def integer(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} 必须是大于等于 {minimum} 的整数")
    return value


def label(row, field):
    value = row.get(field)
    if not isinstance(value, str) or not value.strip() or not value.isprintable():
        raise ValueError(f"{field} 需要非空标识")
    return value


CONDITIONS = ("nthreads", "ngpus", "warmup_iters", "iterations", "aggregated_iterations", "graph",
              "blocking_collectives", "per_iter_timing", "per_iter_skip")
IDENTITY = ("size", "count", "type", "redop", "root", "placement")


def numeric(x):
    return type(x) in (int, float) and math.isfinite(x) and x >= 0


def read_sweep(path):
    data = read_object(path)
    args, config, results = (data.get(k) for k in ("args", "config", "results"))
    if data.get("version") != 4 or not isinstance(config, dict) or not isinstance(results, list) or not results:
        raise ValueError("需要 nccl-tests 格式 v4 的非空 -J 结果")
    if not isinstance(args, list) or not args or not isinstance(args[0], str):
        raise ValueError("请保留 args[0] 中测试程序名")
    program = Path(args[0]).name
    if not re.fullmatch(r"[A-Za-z0-9_]+_perf", program):
        raise ValueError("无法识别集合通信测试程序名")
    devices = config.get("devices")
    if not isinstance(devices, list) or not devices or not all(isinstance(d, dict) for d in devices):
        raise ValueError("缺少设备分组记录")
    layout = sorted((integer(d.get("group"), "group"), integer(d.get("rank"), "rank")) for d in devices)
    if len(layout) != len(set(layout)):
        raise ValueError("设备分组和 Rank 重复")
    check = integer(config.get("validation"), "validation")
    conditions = {k: config.get(k) for k in CONDITIONS}
    conditions["rank_groups"] = layout
    conditions["nccl_version"] = data.get("nccl_version")
    rows = {}
    for index, row in enumerate(results):
        if not isinstance(row, dict):
            raise ValueError("results 项应为对象")
        key = (integer(row.get("size"), "size"), integer(row.get("count"), "count"),
               label(row, "type").strip(), label(row, "redop").strip(), str(int(label(row, "root"))))
        for mode in ("out_of_place", "in_place"):
            m = row.get(mode)
            if m is None:
                continue
            if not isinstance(m, dict) or key + (mode,) in rows:
                raise ValueError("档位重复或结果非法，请按独立尝试拆分")
            wrong, bw, us = (m.get(k) for k in ("nwrong", "bus_bw", "time"))
            if numeric(wrong) and wrong > 0:
                status = "incorrect"
            elif not check or not numeric(wrong):
                status = "unchecked"
            elif not numeric(us) or us <= 0 or not numeric(bw):
                status = "no_device_measurement"
            else:
                status = "valid"
            rows[key + (mode,)] = dict(index=index, status=status, bus_gbps=bw if numeric(bw) else None,
                                       us=us if numeric(us) else None, iterations=integer(row.get("actual_iterations"), "actual_iterations", 1))
    if not rows:
        raise ValueError("没有原地或非原地测量")
    return program, conditions, rows


def analyze(args):
    a, ca, before = read_sweep(args.before)
    b, cb, after = read_sweep(args.after)
    if a != b:
        raise ValueError("两次测试的集合通信不同")
    changed = sorted(k for k in ca if ca[k] != cb[k])
    unknown = sorted(k for k in ca if ca[k] is None or cb[k] is None)
    notes = [f"有变化的配置 {changed}，信息不足 {unknown}。请另查硬件、拓扑和启动参数。"]
    results = []
    for key in sorted(set(before) | set(after)):
        x, y = before.get(key), after.get(key)
        states = [z["status"] if z else "missing" for z in (x, y)]
        delta = None
        if states == ["valid", "valid"] and x["bus_gbps"] > 0:
            delta = 100 * (y["bus_gbps"] / x["bus_gbps"] - 1)
        row = dict(zip(IDENTITY, key))
        if x and y and x["iterations"] != y["iterations"]:
            notes.append(f"{key[0]} B {key[5]} 两轮实际迭代次数不同")
        row.update(before=x, after=y, bus_change_pct=delta)
        results.append(row)
        note = f"{delta:+.2f}%" if delta is not None else f"未计算 {states}"
        notes.append(f"{key[0]} B {key[2]} {key[3]} root={key[4]} {key[5]}　{note}")
    return dict(summary=f"{a}　共 {len(results)} 个档位，变化量仅供观察", details=notes,
                changed_config=changed, unknown_config=unknown, pairs=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-nccl-sweep/v1"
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
