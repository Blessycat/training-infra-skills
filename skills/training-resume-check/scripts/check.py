"""Compare native checkpoints, recovery logs or fingerprints from a single restored optimizer step."""
import argparse
from pathlib import Path
import re
import struct
import zlib

import checkpoints
import native_logs as logs
import resume

IMPORTANT = {"model", "optimizer", "progress", "scheduler", "rng", "data"}
RESTORE = re.compile(r"(?:resum(?:e|ing)|load(?:ed|ing)?|restor(?:ed|ing))\b.*(?:checkpoint|ckpt)", re.I)
FAILED = re.compile(r"(?:fail|error|unable|missing|not found|no checkpoint)", re.I)


def compare_state(a, b):
    left, right = a.report(), b.report()
    missing, differences, matched = [], [], []
    warnings = list(a.notes + b.notes)
    incompatible = []
    if a.step is None or b.step is None:
        warnings.append("至少一侧缺少已提交更新编号，无法证明相同训练边界")
    elif a.step != b.step:
        incompatible.append("更新编号不同")
    if a.world is None or b.world is None:
        warnings.append("并行规模未在两侧状态中完整记录")
    elif a.world != b.world:
        incompatible.append("world size 不同")
    if a.format != b.format or a.layout != b.layout:
        incompatible.append("保存格式、分片或张量布局不同")
    for group in sorted(IMPORTANT | a.values.keys() | b.values.keys()):
        x, y = a.values.get(group, {}), b.values.get(group, {})
        if not x or not y:
            missing.append(dict(section=group, absent=[n for n, d in (("a", x), ("b", y)) if not d]))
            continue
        changed = sorted(k for k in x.keys() | y.keys() if x.get(k) != y.get(k))
        if changed:
            differences.append(dict(section=group, count=len(changed), keys=changed[:24]))
        else:
            matched.append(group)
    if Path(a.source).resolve() == Path(b.source).resolve():
        warnings.append("两侧为同一个路径，仅用于自检")
    if not matched and not differences:
        warnings.append("双方无共同状态")
    status = ("different_contract" if incompatible else "different" if differences else
              "partial" if missing or warnings else "recorded_state_match")
    return dict(a=left, b=right, status=status, missing=missing, differences=differences, matches=matched,
                incompatible=incompatible, warnings=warnings)


def observed(path, rank, attempt, mapping=None, marker=None):
    sources = logs.log_files(path)
    markers = []
    for file in sources:
        if file.name.removesuffix(".gz") == "trainer_state.json":
            continue
        for meta, line in logs.lines(file, mapping):
            if rank is not None and meta["rank"] != rank or attempt is not None and meta["attempt"] != attempt:
                continue
            if RESTORE.search(line) or (marker and marker in line):
                meta.pop("projection", None)
                number = re.search(r"(?:checkpoint|step|iteration)[- _=:]+(\d+)", line, re.I)
                markers.append(dict(meta, failed=bool(FAILED.search(line)),
                                    referenced_step=int(number[1]) if number else None))
    rows = logs.one(path, rank=rank, attempt=attempt, mapping=mapping,
                    fields=["loss", "lr", "grad_norm", "step_s", "tps", "consumed_samples", "consumed_tokens", "skipped"])
    return markers, rows


def paired_logs(a, b, args):
    _, left = observed(a, args.rank, args.attempt_a, args.field)
    markers, right = observed(b, args.rank, args.attempt_b, args.field_b or args.field, args.restore_marker)
    if (left[0]["rank"], left[0]["local_rank"]) != (right[0]["rank"], right[0]["local_rank"]):
        raise ValueError("进程视角不同，请指定同一 Rank")
    boundary = args.boundary
    same_source = [m for m in markers if all(m.get(k) == right[0].get(k) for k in ("file", "rank", "local_rank", "attempt"))]
    if same_source and right[0].get("line") is not None:
        line = same_source[-1]["line"]
        right = [r for r in right if r["line"] > line]
    if boundary is not None:
        right = [r for r in right if r["step"] > boundary]
    if not right:
        raise ValueError("没有恢复后的指标记录")
    index = {r["step"]: r for r in left}
    shared = []
    for row in right:
        if row["step"] in index:
            ref = index[row["step"]]
            common = sorted((ref.keys() & row.keys()) & {"loss", "grad_norm", "lr", "consumed_samples",
                                                         "consumed_tokens", "loss_scale", "skipped"})
            shared.append(dict(step=row["step"], a=logs.where(ref), b=logs.where(row),
                               changes={k: [ref[k], row[k]] for k in common
                                        if not logs.finite(ref[k]) or not logs.finite(row[k]) or ref[k] != row[k]},
                               compared=common))
    return dict(restore_messages=markers, first_metric=right[0], common_steps=len(shared),
                comparable_steps=sum(bool(s["compared"]) for s in shared),
                failed_restore=any(m["failed"] for m in markers),
                same_stream_marker=bool(same_source),
                first_difference=next((s for s in shared if s["changes"]), None),
                first_common=shared[0] if shared else None, first_after_boundary_observed=(
                    None if boundary is None else right[0]["step"] == boundary+1))


def is_log(path):
    if path.is_dir():
        if (path / ".metadata").exists() or (path / "trainer_state.json").exists():
            return False
        return not any(p.suffix in {".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".distcp"}
                       for p in path.iterdir())
    return path.name.lower().removesuffix(".gz").endswith((".log", ".out", ".txt", ".err", ".jsonl", ".ndjson", ".csv", ".tsv"))


def analyze(args):
    a, b = args.continuous, args.resumed
    if bool(args.after_a) != bool(args.after_b) or bool(args.log_a) != bool(args.log_b):
        raise ValueError("更新后状态或补充日志必须两侧同时提供")
    if args.boundary is not None and args.boundary < 0:
        raise ValueError("训练边界应为非负整数")
    if (args.field or args.field_b or args.restore_marker is not None) and not (
            args.logs or args.log_a or (is_log(a) and is_log(b))):
        raise ValueError("字段和恢复标记仅用于日志")
    if args.restore_marker is not None and not args.restore_marker.strip():
        raise ValueError("恢复日志标记不能为空")
    if a.is_file() and a.suffix == ".json" and a.name != "trainer_state.json" and not args.logs:
        if args.after_a or args.log_a:
            raise ValueError("单步采集记录已经包含更新前后的状态")
        result = resume.analyze(args)
        result.update(schema="training-resume-check/v1", mode="single_update",
                      warnings=["加载标记来自调用方。结论限定到该次更新、当前 Rank 和采集字段"])
        return result
    details, warnings = [], []
    result = dict(schema="training-resume-check/inspection/v1", details=details, warnings=warnings)
    log_a, log_b = args.log_a, args.log_b
    if args.logs or is_log(a) and is_log(b):
        if args.after_a or args.log_a:
            raise ValueError("纯日志模式不能重复提供状态或补充日志")
        log_a, log_b = a, b
        result.update(mode="logs", status="unverified")
    else:
        left, right = (checkpoints.read(path, args.max_entry_mib) for path in (a, b))
        boundary = compare_state(left, right)
        result.update(mode="checkpoint", boundary=boundary, status=boundary["status"])
        if args.boundary is not None and any(x is not None and x != args.boundary for x in (left.step, right.step)):
            raise ValueError("指定的边界与状态中的步号不同")
        if args.boundary is None and left.step == right.step:
            args.boundary = left.step
        if args.after_a:
            x, y = (checkpoints.read(path, args.max_entry_mib) for path in (args.after_a, args.after_b))
            after = compare_state(x, y)
            if args.boundary is None or x.step != args.boundary+1 or y.step != args.boundary+1:
                raise ValueError("下一次更新需要双方 step 均为 N+1 且边界明确")
            if any(s.world is not None and t.world is not None and s.world != t.world
                   for s, t in ((left, x), (right, y))):
                after["status"] = "different_contract"
                after["incompatible"].append("更新前后的 world size 不一致")
            result["after"] = after
            states = (boundary["status"], after["status"])
            result["status"] = next(k for k in ("different_contract", "different", "partial", "recorded_state_match")
                                    if k in states)
        for label, comparison in (("边界", boundary), ("下一次更新", result.get("after"))):
            if not comparison:
                continue
            warnings.extend(label + "　" + x for x in comparison["warnings"] + comparison["incompatible"])
            details.append(f"{label}　step {comparison['a']['step']} / {comparison['b']['step']}，"
                           f"共同内容相同 {comparison['matches']}")
            if comparison["missing"]:
                details.append(f"{label}　缺失状态 {[m['section'] for m in comparison['missing']]}")
            for diff in comparison["differences"]:
                details.append(f"{label}　{diff['section']} 变化 {diff['count']} 项　{diff['keys'][:6]}")
        warnings.append("只核对可读的已保存内容，无法从 Checkpoint 单独证明加载成功或更新输入相同")
    if log_a:
        data = result["logs"] = paired_logs(log_a, log_b, args)
        details.append(f"恢复相关日志 {len(data['restore_messages'])} 条，首个可见训练步 {data['first_metric']['step']}，"
                       f"共同步 {data['common_steps']}")
        for item in data["restore_messages"][:6]:
            details.append(f"{logs.where(item)}　{'疑似失败' if item['failed'] else '恢复相关记录'}")
        if data["failed_restore"]:
            warnings.append("日志存在疑似恢复失败，核对是否从头训练、跳过状态或回退至其他检查点")
        if not data["same_stream_marker"]:
            warnings.append("未找到与候选指标同一进程、同一尝试的恢复标记")
        if not data["comparable_steps"]:
            warnings.append("缺少同时记录了相同指标的共同步，不能判断数值连续性")
        if data["first_difference"]:
            diff = data["first_difference"]
            details.append(f"首个可见变化 step {diff['step']}　{diff['changes']}　{diff['a']}，{diff['b']}")
        warnings.append("加载消息和首次打印的指标不能证明完整恢复。日志差值按原打印精度比较")
    result["summary"] = "续训核验　" + {"different_contract": "对照条件不同", "different": "存在状态差异",
                                     "partial": "仅部分状态可比", "recorded_state_match": "已核对的状态一致",
                                     "unverified": "日志观察"}[result["status"]]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    for name in ("continuous", "resumed"):
        parser.add_argument(name, type=Path)
    for key in ("after-a", "after-b", "log-a", "log-b"):
        parser.add_argument("--" + key, type=Path)
    for key in ("rank", "boundary", "attempt-a", "attempt-b"):
        parser.add_argument("--" + key, type=int)
    parser.add_argument("--max-entry-mib", type=int, default=2048, help="DCP 单条记录上限")
    parser.add_argument("--logs", action="store_true", help="按原始日志比较两次运行")
    parser.add_argument("--json", action="store_true")
    logs.add_fields(parser, paired=True, targets={"loss", "grad_norm", "lr", "loss_scale", "skipped", "tps",
                                                "step_s", "step_ms", "step_us", "phase", "consumed_samples",
                                                "consumed_tokens"})
    parser.add_argument("--restore-marker", help="已核实的自定义恢复标记，原样查找")
    args = parser.parse_args()
    try:
        logs.report(analyze(args), args.json)
    except ImportError as exc:
        parser.error(f"当前格式需要 {exc.name}，请在兼容的 PyTorch CPU、NumPy 和 Safetensors 环境运行")
    except (ValueError, OSError, OverflowError, RuntimeError, TypeError, EOFError, struct.error, zlib.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
