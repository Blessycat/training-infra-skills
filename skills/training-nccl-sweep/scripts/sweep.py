"""NCCL 通信基线对照。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import math
import gzip
import re


def unique(pairs):
    data = {}
    for key, value in pairs:
        if key in data:
            raise ValueError("JSON 字段重复")
        data[key] = value
    return data


def read_object(content):
    data = json.loads(content, object_pairs_hook=unique)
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


def text_sweep(body, program_hint):
    """Use column names so extended per-iteration columns cannot shift in-place metrics."""
    programs, layout, rows = set(), [], {}
    conditions = dict.fromkeys(CONDITIONS + ("rank_groups", "nccl_version"))
    check, positions, footer, header_count = None, None, None, 0
    for number, line in enumerate(body.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        program = re.search(r"Collective test (?:starting|concluded):\s*(\S+)", line)
        if program:
            programs.add(Path(program[1]).name)
        if line.startswith("#"):
            cols = line[1:].split()
            if cols[:5] == ["size", "count", "type", "redop", "root"]:
                header_count += 1
                if "cputime" in cols:
                    raise ValueError("主机计时不能用作设备计时")
                positions = [i for i, col in enumerate(cols) if col == "time"]
                if len(positions) != 2 or any(cols[i:i+4] != ["time", "algbw", "busbw", "#wrong"]
                                              for i in positions):
                    raise ValueError("表头中缺少两组 time/algbw/busbw/#wrong")
                conditions["per_iter_timing"] = int("i_p99" in cols)
            if "nThread" in line:
                for field, key in (("nThread", "nthreads"), ("nGpus", "ngpus"), ("warmup iters:", "warmup_iters"),
                                   ("agg iters:", "aggregated_iterations"), ("graph:", "graph")):
                    value = re.search(r"\b" + field + r"\s*(\d+)", line)
                    if value:
                        conditions[key] = int(value[1])
                tests = re.search(r"warmup iters:\s*\d+\s+iters:\s*(\d+)", line)
                if tests:
                    conditions["iterations"] = int(tests[1])
            valid = re.search(r"\bvalidation:\s*(\d+)", line)
            if valid:
                check = int(valid[1])
            device = re.search(r"Rank\s+(\d+)\s+Group\s+(\d+)", line)
            if device:
                layout.append((int(device[2]), int(device[1])))
            errors = re.search(r"Out of bounds values\s*:\s*(\d+)", line)
            if errors:
                footer = int(errors[1])
            continue
        if not positions or not re.match(r"^\d+\s+\d+\s+", line):
            continue
        cells = line.split()
        if len(cells) < positions[1] + 4:
            raise ValueError(f"第 {number} 行数据截断或只含一种模式")
        key = (int(cells[0]), int(cells[1]), cells[2], cells[3], str(int(cells[4])))
        for mode, i in zip(("out_of_place", "in_place"), positions):
            if key + (mode,) in rows:
                raise ValueError(f"第 {number} 行档位重复，请指定单次测量")
            us, bw, wrong = cells[i], cells[i+2], cells[i+3]
            us, bw, wrong = (None if x.upper() in ("N/A", "-") else float(x) for x in (us, bw, wrong))
            if numeric(wrong) and wrong > 0:
                status = "incorrect"
            elif not check or not numeric(wrong):
                status = "unchecked"
            elif not numeric(us) or us <= 0 or not numeric(bw):
                status = "no_device_measurement"
            else:
                status = "valid"
            rows[key + (mode,)] = dict(line=number, status=status, bus_gbps=bw if numeric(bw) else None,
                                       us=us if numeric(us) else None, iterations=None)
    if len(set(layout)) != len(layout) or header_count > 1 or len(programs) > 1:
        raise ValueError("同一文件有多次测量或重复设备")
    if not rows:
        raise ValueError("缺少 nccl-tests 标准表头或结果行")
    conditions["rank_groups"] = sorted(layout) or None
    conditions["validation"] = check
    conditions["out_of_bounds"] = footer
    if footer and not any(v["status"] == "incorrect" for v in rows.values()):
        for item in rows.values():
            item["status"] = "validation_failed"
    if program_hint and programs and program_hint not in programs:
        raise ValueError("--program 与日志中的测试程序冲突")
    return next(iter(programs), program_hint), conditions, rows


def read_sweep(path, program_hint=None):
    if program_hint and not re.fullmatch(r"[A-Za-z0-9_]+_perf", program_hint):
        raise ValueError("--program 需要测试程序名")
    with (gzip.open if path.suffix == ".gz" else open)(path, "rt", encoding="utf-8-sig") as src:
        body = src.read()
    if not body.lstrip().startswith("{"):
        return text_sweep(body, program_hint)
    data = read_object(body)
    args, config, results = (data.get(k) for k in ("args", "config", "results"))
    if data.get("version") != 4 or not isinstance(config, dict) or not isinstance(results, list) or not results:
        raise ValueError("需要 nccl-tests 格式 v4 的非空 -J 结果")
    if not isinstance(args, list) or not args or not isinstance(args[0], str):
        raise ValueError("请保留 args[0] 中测试程序名")
    program = Path(args[0]).name
    if not re.fullmatch(r"[A-Za-z0-9_]+_perf", program):
        raise ValueError("无法识别集合通信测试程序名")
    if program_hint and program_hint != program:
        raise ValueError("--program 与 JSON 记录冲突")
    devices = config.get("devices")
    if not isinstance(devices, list) or not devices or not all(isinstance(d, dict) for d in devices):
        raise ValueError("缺少设备分组记录")
    layout = sorted((integer(d.get("group"), "group"), integer(d.get("rank"), "rank")) for d in devices)
    if len(layout) != len(set(layout)):
        raise ValueError("设备分组和 Rank 重复")
    check = integer(config.get("validation"), "validation")
    conditions = {k: config.get(k) for k in CONDITIONS}
    conditions["rank_groups"] = layout
    conditions["validation"] = check
    conditions["out_of_bounds"] = None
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


def selection(rows, bounds):
    if bounds is None:
        return rows
    if not 0 <= bounds[0] <= bounds[1]:
        raise ValueError("消息字节范围需要 0 ≤ 下限 ≤ 上限")
    return {k: v for k, v in rows.items() if bounds[0] <= k[0] <= bounds[1]}


def group_sizes(config):
    members = {}
    for group, rank in config.get("rank_groups") or []:
        members.setdefault(group, set()).add(rank)
    return sorted(len(ranks) for ranks in members.values())


def analyze(args):
    a, ca, before = read_sweep(args.before, args.program)
    before = selection(before, args.size_range)
    if args.group_size is not None and args.group_size < 1:
        raise ValueError("--group-size 应为实际参与通信的正整数进程数")
    if not args.after:
        if not before:
            raise ValueError("所选消息范围内没有实测档位")
        results = [dict(zip(IDENTITY, k), **v) for k, v in sorted(before.items())]
        details = [f"{r['size']} B {r['type']} {r['placement']}　{r['us']} us，{r['bus_gbps']} GB/s，"
                   f"{r['status']}" for r in results]
        sizes = group_sizes(ca)
        matched = all(n == args.group_size for n in sizes) if sizes and args.group_size else None
        if args.group_size and matched is not True:
            details.append("测试的 Rank 分组缺失或与目标规模不同，不能直接用作训练通信基线")
        return dict(summary=f"{a or '未知程序'}　{len(results)} 个档位", details=details,
                    rows=results, config=ca, group_sizes=sizes, target_group_match=matched,
                    size_range=args.size_range)
    b, cb, after = read_sweep(args.after, args.program)
    if not a or not b:
        raise ValueError("旧版日志未记录集合通信名称，请用 --program 指明两轮相同的测试程序")
    if a != b:
        raise ValueError("两次测试的集合通信不同")
    after = selection(after, args.size_range)
    if not before and not after:
        raise ValueError("两次测量在所选消息范围内均无实测档位")
    changed = sorted(k for k in ca if ca[k] != cb[k] and k != "out_of_bounds")
    incompatible = [k for k in changed if k != "nccl_version" and ca[k] is not None and cb[k] is not None]
    sizes = [group_sizes(config) for config in (ca, cb)]
    if args.group_size and any(not s or any(n != args.group_size for n in s) for s in sizes):
        incompatible.append("expected_group_size")
    unknown = sorted(k for k in ca if k != "out_of_bounds" and (ca[k] is None or cb[k] is None))
    notes = [f"有变化的配置 {changed}，信息不足 {unknown}。请另查硬件、拓扑和启动参数。"]
    if incompatible:
        notes.append(f"分组或测量条件不兼容，仅保留原值 {incompatible}")
    results = []
    for key in sorted(set(before) | set(after)):
        x, y = before.get(key), after.get(key)
        states = [z["status"] if z else "missing" for z in (x, y)]
        delta = None
        reasons = list(incompatible)
        if states != ["valid", "valid"]:
            reasons.extend("baseline:" + states[0] if i == 0 else "candidate:" + states[1]
                           for i in (0, 1) if states[i] != "valid")
        if x and y and x["iterations"] != y["iterations"]:
            reasons.append("actual_iterations")
        if not reasons:
            if x["bus_gbps"] > 0:
                delta = 100 * (y["bus_gbps"] / x["bus_gbps"] - 1)
            else:
                reasons.append("zero_baseline")
        row = dict(zip(IDENTITY, key))
        row.update(before=x, after=y, bus_change_pct=delta, withheld=reasons)
        results.append(row)
        note = f"{delta:+.2f}%" if delta is not None else f"未计算 {reasons}"
        notes.append(f"{key[0]} B {key[2]} {key[3]} root={key[4]} {key[5]}　{note}")
    return dict(summary=f"{a}　共 {len(results)} 个档位，变化量仅供观察", details=notes,
                changed_config=changed, unknown_config=unknown, pairs=results,
                size_range=args.size_range, group_sizes=sizes, incompatible=incompatible)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path, nargs="?")
    parser.add_argument("--program", help="仅当两次测试为同一个 *_perf 程序时指定")
    parser.add_argument("--size-range", type=int, nargs=2, metavar=("MIN_BYTES", "MAX_BYTES"),
                        help="按已核实的测试 size 字节口径筛选，包含两端")
    parser.add_argument("--group-size", type=int, help="与测试记录中的各组成员数量核对，不能从单进程卡数推断")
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
    except (ValueError, OSError, OverflowError, RecursionError, EOFError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
