"""Compare training runs or calculate observed strong/weak scaling directly from existing logs."""
import argparse
from collections import defaultdict
import csv
from fractions import Fraction
import json
import math
from pathlib import Path
from statistics import median
import zlib

import compare
import native_logs as logs
import scaling
import trainlog
from summary import report

COLUMNS = {"loss", "grad_norm", "memory_gib", "step_s", "effective_tokens", "effective_samples", "tps"}


def normalize(row):
    # Keep reported throughput apart from effective global work.
    data = {"step": row["step"]}
    for key in ("rank", "attempt"):
        if row.get(key) is not None:
            data[key] = row[key]
    if "phase" in row:
        data["phase"] = row["phase"] if row["phase"] in trainlog.PHASES else "other"
    for key in COLUMNS & row.keys():
        value = row[key]
        if key.startswith("effective_"):
            if not logs.finite(value) or value < 0 or int(value) != value:
                raise ValueError("有效工作量必须是非负整数")
            value = int(value)
        data["seconds" if key == "step_s" else key] = float(value) if isinstance(value, str) else value
    record = trainlog.checked(data)
    for key in ("file", "history_index", "local_rank", "samples", "tokens", "lr", "skipped", "time"):
        if key in row:
            record[key] = row[key]
    record["line"] = row["line"] if row.get("line") is not None else row["history_index"]+1
    return record


def stream(path, rank, attempt, skip, mapping=None):
    rows = logs.one(path, rank=rank, attempt=attempt, fields=COLUMNS, mapping=mapping)
    first = rows[0]
    values = [normalize(row) for row in rows]
    for row in values[:skip]:
        row["phase"] = "warmup"
    meta = dict(file=first["file"], rank=first["rank"], local_rank=first["local_rank"],
                attempt=first["attempt"], unbound_times_in_file=None,
                location="log_history (one-based)" if "history_index" in first else "line")
    return values, meta


def percentile(rows, key):
    data = sorted(row[key] for row in rows if key in row and logs.finite(row[key]))
    return data[math.ceil(len(data)*0.95)-1] if data and len(data) == len(rows) else None


def paired(args):
    facts = {}
    if args.facts:
        with args.facts.open(encoding="utf-8-sig") as file:
            facts = json.load(file, object_pairs_hook=trainlog.distinct)
        compare.validate_facts(facts)
    for key in compare.LIMITS:
        value = getattr(args, key)
        if value is not None and key in facts and value != facts[key]:
            raise ValueError(f"{key} 与已有条件记录冲突")
        if value is not None:
            facts[key] = value
    rows, streams = [], {}
    for side in ("a", "b"):
        path = getattr(args, side)
        devices = getattr(args, "devices_" + side)
        if devices is not None:
            run = facts.setdefault(side, {})
            if run.setdefault("devices", devices) != devices:
                raise ValueError("卡数与条件记录冲突")
        data, meta = stream(path, getattr(args, "rank_" + side), getattr(args, "attempt_" + side),
                            args.skip_first, args.field if side == "a" else (args.field_b or args.field))
        rows.append(data)
        streams[side] = meta
    observations = compare.compare(*rows, facts, args.steps, args.work_unit)
    observations.update(streams=streams)
    common = observations["window"]["common"]
    warnings = []
    for side in ("a", "b"):
        selected = [pair[side] for pair in observations["pairs"]]
        stats = observations[side]
        stats["seconds"]["p95"] = percentile(selected, "seconds")
        batch_rates = [row["samples"]/row["seconds"] for row in selected
                       if logs.finite(row.get("samples")) and row["samples"] > 0 and row.get("seconds")]
        stats["nominal_samples_per_second"] = median(batch_rates) if len(batch_rates) == len(selected) else None
        if any(row.get("skipped") not in (None, 0) for row in selected):
            warnings.append(f"{side.upper()} 存在跳过更新记录，当前观察不能用作有效吞吐验收")
            observations["throughput"]["state"] = "not_comparable"
            observations["comparability"]["state"] = "not_comparable"
            if "skipped_update" not in observations["comparability"]["conflicts"]:
                observations["comparability"]["conflicts"].append("skipped_update")
        if any("history_index" in row for row in selected):
            warnings.append(f"{side.upper()} 来源为 Trainer，行号表示 log_history 从 1 开始的记录序号")
    a, b = observations["a"], observations["b"]
    have_tps = a["tps"]["count"] == b["tps"]["count"] == len(common)
    observations["logged_tps_change_pct"] = compare.pct(a["tps"]["median"], b["tps"]["median"]) if have_tps else None
    if have_tps:
        warnings.append("TPS 按日志打印值对比，未将其转换为全局有效工作量")
    if streams["a"]["local_rank"] != streams["b"]["local_rank"]:
        warnings.append("本地进程视角不同，无法确认可比")
        observations["throughput"]["state"] = "not_comparable"
        observations["comparability"]["state"] = "not_comparable"
        observations["comparability"]["conflicts"].append("rank_view")
    if len(common) != common[-1] - common[0] + 1:
        warnings.append("共同记录不连续，步时统计仅代表已打印观测，无法代表区间总耗时")
    if not args.steps and not args.skip_first:
        warnings.append("仅排除日志明确标记的非稳态记录，建议核对预热及保存周期")
    observations["warnings"] = warnings
    return observations


def scaling_report(args):
    if not args.mode:
        raise ValueError("指定 --mode strong 或 weak")
    if len(args.run) < 2:
        raise ValueError("需要至少两种设备规模的 --run 记录")
    selected, seen = [], set()
    for spec in args.run:
        count, sep, value = spec.partition("=")
        if not sep or not count.isdecimal() or int(count) <= 0 or not value:
            raise ValueError("--run 使用 设备数=日志路径")
        n, path = int(count), Path(value)
        rows = logs.one(path, rank=args.rank, attempt=args.attempt, fields=("tps", "step_s"), mapping=args.field)[args.skip_first:]
        if args.steps:
            rows = [r for r in rows if args.steps[0] <= r["step"] <= args.steps[1]]
        rows = [r for r in rows if r.get("phase", "steady") == "steady"]
        if not rows:
            raise ValueError(f"{path} 中所选窗口无测量")
        file = Path(rows[0]["file"]).resolve()
        if file in seen:
            raise ValueError("同一份运行文件不能重复计为另一次试验")
        seen.add(file)
        if any(r.get("skipped") not in (0, None) or any(k in r and not logs.finite(r[k])
               for k in ("loss", "grad_norm")) for r in rows):
            raise ValueError("测量窗口发现非有限指标或跳步，先排查数值")
        selected.append((n, rows))
    rows = [r for _, batch in selected for r in batch]
    categories = [(unit, field) for unit in ("tokens", "samples") if args.work_unit in (None, unit)
                  for field in ("effective_" + unit, unit) if all(field in row for row in rows)]
    if len({unit for unit, _ in categories}) > 1:
        raise ValueError("日志同时包含样本和 token 口径，请指定 --work-unit")
    unit, key = categories[0] if categories else (args.work_unit, None)
    if not unit or key is None and args.units_per_update is None and args.units_per_device is None:
        raise ValueError("需要日志中的工作量，或 --work-unit 配合 --units-per-update 或 --units-per-device")
    if args.tps_scope and unit != "tokens":
        raise ValueError("TPS 只能用于 token 口径")
    if len({(batch[0]["rank"], batch[0]["local_rank"]) for _, batch in selected}) > 1:
        raise ValueError("不同规模的记录需使用相同的进程视角")
    grouped, controls, trials = defaultdict(list), set(), []
    for n, batch in selected:
        declared = args.units_per_device * n if args.units_per_device is not None else args.units_per_update
        work = []
        for row in batch:
            amount = row.get(key) if key else declared
            if not logs.finite(amount) or amount <= 0 or amount != int(amount):
                raise ValueError("工作量必须是正整数")
            if declared is not None and declared != amount:
                raise ValueError("声明的工作量与日志冲突")
            if not key:
                for item in ("effective_" + unit, unit):
                    if item in row and row[item] != amount:
                        raise ValueError("日志中的部分工作量与声明冲突")
            controls.add(Fraction(int(amount), n if args.mode == "weak" else 1))
            work.append(int(amount))
        if args.tps_scope:
            tps = [r.get("tps") for r in batch]
            if not all(logs.finite(v) and v > 0 for v in tps):
                raise ValueError("并非所有规模都记录了有效 TPS")
            rate = median(tps) * (n if args.tps_scope == "per-device" else 1)
        else:
            durations = [r.get("step_s") for r in batch]
            if not all(logs.finite(v) and v > 0 for v in durations):
                raise ValueError("缺少有效步时。仅有 TPS 时需明确 --tps-scope global 或 per-device")
            rate = sum(work) / math.fsum(durations)
        if not math.isfinite(rate) or rate <= 0:
            raise ValueError("吞吐超出范围")
        grouped[n].append(rate)
        trials.append(dict(devices=n, file=batch[0]["file"], rank=batch[0]["rank"], rate=rate,
                           first=batch[0]["step"], last=batch[-1]["step"], observations=len(batch),
                           units_per_update=work[0]))
    if len(controls) != 1:
        raise ValueError("strong 需要全局每步工作量固定，weak 需要每设备工作量固定")
    result = scaling.summarize(grouped, min(grouped) if args.base is None else args.base, args.mode, unit)
    result.update(schema="training-run-compare/scaling/v1", trials=trials,
                  measurement=args.tps_scope or "step_s", work_field=key or "declared",
                  warnings=["扩展效率只描述所选观测。核实硬件、模型、精度、批量含义和运行环境后再做归因"])
    if key in ("samples", "tokens"):
        result["warnings"].append("当前为名义批量口径，不能当作全局有效工作量")
    if args.tps_scope:
        result["warnings"].append("使用观测 TPS 中位数。per-device 要求日志给出全局平均每卡吞吐")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for side in ("a", "b"):
        parser.add_argument(side, nargs="?", type=Path)
        for name in ("rank", "attempt", "devices"):
            parser.add_argument("--" + name + "-" + side, type=int)
    parser.add_argument("--steps", nargs=2, type=int, metavar=("FIRST", "LAST"))
    parser.add_argument("--skip-first", type=int, default=0, help="每条指标流先排除的观测点数")
    parser.add_argument("--work-unit", choices=("tokens", "samples"))
    parser.add_argument("--facts", type=Path, help="仅当已有实验条件记录时使用")
    for name in sorted(compare.LIMITS):
        parser.add_argument("--" + name.replace("_", "-"), type=float)
    scaling_args = parser.add_argument_group("直接读取多轮日志进行扩展分析")
    scaling_args.add_argument("--run", action="append", default=[], metavar="DEVICES=PATH")
    scaling_args.add_argument("--mode", choices=("strong", "weak"))
    scaling_args.add_argument("--base", type=int)
    scaling_args.add_argument("--rank", type=int)
    scaling_args.add_argument("--attempt", type=int)
    scaling_args.add_argument("--tps-scope", choices=("global", "per-device"))
    group = scaling_args.add_mutually_exclusive_group()
    group.add_argument("--units-per-update", type=int)
    group.add_argument("--units-per-device", type=int)
    out = parser.add_mutually_exclusive_group()
    out.add_argument("--html", action="store_true")
    out.add_argument("--json", action="store_true")
    logs.add_fields(parser, paired=True, targets=COLUMNS | {"step_ms", "step_us", "memory_mib", "memory_bytes",
                                                          "phase", "samples", "tokens", "lr", "skipped"})
    args = parser.parse_args()
    try:
        if args.skip_first < 0 or args.steps and not 0 <= args.steps[0] <= args.steps[1]:
            raise ValueError("跳过点数或步号窗口无效")
        if args.run:
            incompatible = ("a", "b", "facts", "rank_a", "rank_b", "attempt_a", "attempt_b",
                            "devices_a", "devices_b", "field_b", *compare.LIMITS)
            if args.html or any(getattr(args, key) is not None for key in incompatible):
                raise ValueError("扩展分析不能混用 A/B 选项或 HTML")
            logs.report(scaling_report(args), args.json)
            return
        if not args.a or not args.b or any(getattr(args, key) is not None for key in (
                "base", "rank", "attempt", "mode", "units_per_update", "units_per_device", "tps_scope")):
            raise ValueError("提供两个待对比的日志或目录，扩展分析请用多次 --run")
        result = paired(args)
        if args.html:
            from charts import document
            print(document(result))
        elif args.json:
            print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))
        else:
            print(report(result))
    except (ValueError, OSError, OverflowError, RecursionError, csv.Error, EOFError, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
