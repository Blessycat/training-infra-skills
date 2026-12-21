"""Check a fixed sample batch or a compatible TorchTitan configuration and short-run evidence."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

from recipe import boolean, check_recipe, integer, issue


# Each assertion must be backed by the declared run. Unknowns are omitted.
ASSERTIONS = {
    "assets_loaded": "实际权重和训练数据加载成功",
    "path_verified": "目标实现实际执行且没有静默回退",
    "finite": "观测到的 loss 与梯度均为有限值",
    "parameters_updated": "目标参数发生有效更新",
    "checkpoint_written": "实际写出可定位的保存记录",
    "masks_checked": "按实际损失定义核对了目标、掩码和有效计数",
}
FIELDS = set(ASSERTIONS) | {
    "config_sha256", "world_size", "observed_ranks", "updates",
    "supervised_tokens_by_dp", "peak_gib", "budget_gib", "run_id",
}


def no_duplicates(items):
    obj = {}
    for key, val in items:
        if key in obj:
            raise ValueError(f"重复字段 {key!r}")
        obj[key] = val
    return obj


def invalid_constant(value):
    raise ValueError(f"非法 JSON 数值 {value}")


def parse(raw, toml=False):
    text = raw.decode("utf-8-sig")
    if toml:
        try:
            import tomllib
        except ImportError as exc:
            raise ValueError("TOML 需要 Python 3.11+，也可改用展开后的 JSON") from exc
        result = tomllib.loads(text)
    else:
        result = json.loads(text, object_pairs_hook=no_duplicates, parse_constant=invalid_constant)
    if not isinstance(result, dict):
        raise ValueError("顶层需为配置对象")
    return result


def check_shards(record, result):
    field = "supervised_tokens_by_dp"
    if field not in record:
        issue(result, "unverified", field, "逐个独立 DP 分片核对首个代表性批次的有效目标数")
        return
    counts = record[field]
    if not isinstance(counts, list):
        raise ValueError(f"{field} 应是按 DP 编号排列的数组")
    for i, count in enumerate(counts):
        integer(count, f"{field}[{i}]", zero=True)
    dp = result.get("mesh", {}).get("dp")
    if dp is None:
        issue(result, "unverified", field, "并行网格未确认，无法把计数对应到独立数据分片")
        return
    if len(counts) != dp:
        issue(result, "blockers", field, f"应有 {dp} 个独立 DP 分片，实际给出 {len(counts)} 个")
        return
    empty = [i for i, count in enumerate(counts) if not count]
    result["supervision"] = {"total": sum(counts), "empty_dp": empty}
    if empty:
        issue(result, "blockers", field, f"独立 DP 分片 {empty} 的有效监督为零，核查数据和掩码")


def check_run(record, result):
    if record.keys() - FIELDS:
        raise ValueError(f"未知短训证据字段 {sorted(record.keys() - FIELDS)}")
    if (record.get("config_sha256") != result["config_sha256"] or
            integer(record.get("world_size"), "world_size") != result["world_size"]):
        raise ValueError("短训证据与配置内容或卡数不符，拒绝混用不同实验")
    run_id = record.get("run_id")
    if not isinstance(run_id, str) or not run_id.strip():
        raise ValueError("请提供短训记录的 run_id")
    result["run_id"] = run_id
    check_shards(record, result)
    if "observed_ranks" not in record:
        issue(result, "unverified", "observed_ranks", "从同一次启动的日志确认全局进程是否到齐")
    else:
        ranks = record["observed_ranks"]
        if not isinstance(ranks, list):
            raise ValueError("observed_ranks 应为整数数组")
        for rank in ranks:
            integer(rank, "observed_ranks", zero=True)
        world = result["world_size"]
        if len(ranks) != world or len(set(ranks)) != world or any(rank >= world for rank in ranks):
            issue(result, "blockers", "observed_ranks", f"需要无重复地覆盖 Rank 0 至 {world - 1}")
    if "updates" not in record:
        issue(result, "unverified", "updates", "补充实际提交的优化器更新数")
    elif integer(record["updates"], "updates", zero=True) == 0:
        issue(result, "blockers", "updates", "没有完成一次优化器更新")
    for name, message in ASSERTIONS.items():
        if name not in record:
            issue(result, "unverified", name, "待确认　" + message)
        elif not boolean(record[name], name):
            issue(result, "blockers", name, "检查失败　" + message)
    for key in ("peak_gib", "budget_gib"):
        if key in record:
            val = record[key]
            if type(val) not in (float, int) or not math.isfinite(val) or val <= 0:
                raise ValueError(f"{key} 需要正的有限 GiB 数值")
    if "peak_gib" not in record or "budget_gib" not in record:
        issue(result, "unverified", "peak_gib", "用相同统计口径核对全卡最大显存与事先约定的预算")
    elif record["peak_gib"] > record["budget_gib"]:
        issue(result, "blockers", "peak_gib", "短训显存峰值已超出预算")


def inspect(raw, world, evidence=None, toml=False, *, document=None):
    config = parse(raw, toml) if document is None else document
    integer(world, "world_size")
    if "world_size" in config and integer(config["world_size"], "world_size") != world:
        raise ValueError("输入卡数与配置的 world_size 冲突")
    result = {"schema": "training-preflight/v1", "config_sha256": hashlib.sha256(raw).hexdigest(),
              "world_size": world, "blockers": [], "unverified": [], "notes": []}
    check_recipe(config, result)
    if evidence is None:
        issue(result, "unverified", "short_run", "仅核对静态配置，需补充对应的短训记录与各 DP 分片监督计数")
    else:
        check_run(evidence, result)
    result["status"] = ("blocked" if result["blockers"] else
                        "unverified" if result["unverified"] else "checks_passed")
    return result


STATES = {
    "blocked": ("有阻塞项", 1),
    "unverified": ("仍有未验证项", 3),
    "checks_passed": ("所列检查通过", 0),
}


def fixed_batch(world, replicas, micro, accumulation, declared=None):
    """Uniform fixed-size sample batches with equal-sized data replica groups."""
    integer(world, "world_size")
    for key, value in (("data_replicas", replicas), ("micro_batch_size", micro),
                       ("accumulation_steps", accumulation), ("global_batch_size", declared)):
        if value is not None:
            integer(value, key)
    result = dict(schema="training-preflight/v1", world_size=world, config_sha256=None,
                  blockers=[], unverified=[], notes=[],
                  batch=dict(mode="fixed_samples", data_replicas=replicas,
                             local_samples=micro, accumulation=accumulation,
                             declared_global_samples=declared))
    batch = result["batch"]
    for param in ("data_replicas", "local_samples", "accumulation"):
        if batch[param] is None:
            issue(result, "unverified", param, "缺少实际生效值，不推断训练框架默认配置")
    if replicas is not None and world % replicas:
        issue(result, "blockers", "data_replicas", "相同大小的副本组无法均分全局进程，请先确认拓扑")
    if not result["blockers"] and not result["unverified"]:
        expected = replicas * micro * accumulation
        batch["global_samples"] = expected
        if declared is not None and declared != expected:
            issue(result, "blockers", "global_batch_size",
                  f"声明值 {declared} 与每次更新预计消费的 {expected} 个样本不一致")
    issue(result, "unverified", "short_run", "仅核算固定样本批量，实际工作量与更新情况需另行核实")
    result["status"] = "blocked" if result["blockers"] else "unverified"
    return result


def render(r):
    lines = [STATES[r["status"]][0]]
    if r["config_sha256"]:
        lines.append(f"配置 SHA-256　{r['config_sha256']}")
    if r["batch"]["mode"] == "fixed_samples":
        lines.append(f"全局进程 {r['world_size']}，独立数据副本 {r['batch']['data_replicas']}，"
                     f"每副本微批样本数 {r['batch']['local_samples']}")
    if "mesh" in r:
        mesh = r["mesh"]
        lines.append(f"{r['world_size']} 卡，独立 DP {mesh['dp']}，每组分片 {mesh['shard']}，"
                     f"TP {mesh['tp']}，CP {mesh['cp']}，PP {mesh['pp']}，EP {mesh['ep']}")
    batch = r["batch"]
    for key, name in [("global_samples", "全局批量（样本）"), ("nominal_slots", "名义输入槽位"),
                      ("global_slots", "全局输入槽位"), ("accumulation", "梯度累积次数")]:
        if batch.get(key) is not None:
            lines.append(f"{name}　{batch[key]}")
    if "supervision" in r:
        lines.append(f"抽检批次有效监督 token　{r['supervision']['total']}")
    for key, label in [("blockers", "阻塞"), ("unverified", "待验证"), ("notes", "提示")]:
        for finding in r[key]:
            lines.append(f"- {label}　{finding['field']}　{finding['reason']}")
    if batch["mode"] != "fixed_samples":
        lines.append("只检查已提供的配置与短训记录。输入槽位不能代替监督量，保存成功也不能证明恢复等价。")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("config", type=Path, nargs="?", help="compatible resolved TorchTitan JSON or TOML")
    parser.add_argument("--data-replicas", type=int, help="number of independent input replicas")
    parser.add_argument("--micro-batch-size", type=int, help="samples per replica and microbatch")
    parser.add_argument("--accumulation-steps", type=int, help="microbatches per optimizer update")
    parser.add_argument("--global-batch-size", type=int, help="declared global samples per update")
    parser.add_argument("--world-size", required=True, type=int, help="actual number of global ranks")
    parser.add_argument("--evidence", type=Path, help="optional short-run JSON")
    parser.add_argument("--json", action="store_true", help="write a structured report to stdout")
    args = parser.parse_args()
    try:
        direct = (args.data_replicas, args.micro_batch_size, args.accumulation_steps, args.global_batch_size)
        if args.config is None:
            if all(v is None for v in direct) or args.evidence:
                raise ValueError("请提供固定批量参数或配置文件。--evidence 需要对应的配置文件")
            report = fixed_batch(args.world_size, *direct)
        else:
            if any(v is not None for v in direct):
                raise ValueError("固定批量参数与框架配置应分别检查，避免单位混用")
            record = parse(args.evidence.read_bytes()) if args.evidence else None
            report = inspect(args.config.read_bytes(), args.world_size, record, args.config.suffix.lower() == ".toml")
        print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) if args.json else render(report))
    except (OSError, ValueError, OverflowError) as exc:
        print(f"无法检查　{exc}", file=sys.stderr)
        return 2
    return STATES[report["status"]][1]


if __name__ == "__main__":
    raise SystemExit(main())
