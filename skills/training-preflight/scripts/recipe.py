"""Two explicitly versioned TorchTitan layout checks. No framework imports."""


def section(document, name):
    value = document.get(name, {})
    if not isinstance(value, dict):
        raise ValueError(f"{name} 必须是对象")
    return value


def integer(value, name, *, auto=False, zero=False):
    if type(value) is not int or (value < (0 if zero else 1) and not (auto and value == -1)):
        raise ValueError(f"{name} 的整数值不在支持范围内")
    return value


def boolean(value, name):
    if type(value) is not bool:
        raise ValueError(f"{name} 必须为布尔值")
    return value


def issue(result, level, field, reason):
    result[level].append({"field": field, "reason": reason})


def absent(result, obj, prefix, keys):
    missing = [k for k in keys if k not in obj]
    for key in missing:
        issue(result, "unverified", prefix + "." + key, "缺少展开值，请检查实际生效配置")
    return bool(missing)


def check_flags(config, result):
    train = section(config, "training")
    if boolean(train.get("debug_moe_force_load_balance", False), "training.debug_moe_force_load_balance"):
        issue(result, "blockers", "training.debug_moe_force_load_balance", "压测强制均衡会改变真实路由")
    backend = section(config, "comm").get("backend")
    if backend is not None and not isinstance(backend, str):
        raise ValueError("comm.backend 需要字符串")
    if backend in ("fake", "real_pp_fake_spmd"):
        issue(result, "blockers", "comm.backend", "当前为模拟通信，不能当作真实分布式训练")
    checkpoint = section(config, "checkpoint")
    if "enable" in checkpoint and not boolean(checkpoint["enable"], "checkpoint.enable"):
        issue(result, "blockers", "checkpoint.enable", "当前关闭了保存，请确认长训恢复方案")
    if "checkpointer" in config and config["checkpointer"] is None:
        issue(result, "blockers", "checkpointer", "没有配置保存器，请确认长训恢复方案")
    profiling = section(config, "profiling")
    if boolean(profiling.get("enable_profiling", False), "profiling.enable_profiling"):
        issue(result, "notes", "profiling.enable_profiling", "确认采集范围与落盘空间，单列采集开销")


def layout(config, result, mode):
    p = section(config, "parallelism")
    names = {
        "replicate": "data_parallel_replicate_degree",
        "shard": "data_parallel_shard_degree",
        "tp": "tensor_parallel_degree",
        "pp": "pipeline_parallel_degree",
        "cp": "context_parallel_degree",
        "ep": "expert_parallel_degree",
    }
    if absent(result, p, "parallelism", names.values()):
        return None
    dims = {key: integer(p[field], "parallelism." + field, auto=key == "shard")
            for key, field in names.items()}
    world = result["world_size"]
    base = dims["replicate"] * dims["tp"] * dims["cp"] * dims["pp"]
    if dims["shard"] == -1:
        dims["shard"] = world // base
    if base * dims["shard"] != world:
        issue(result, "blockers", "parallelism.data_parallel_shard_degree",
              f"replicate × shard × TP × CP × PP = {base * dims['shard']}，实际为 {world} 卡。"
              f"其余四个轴的乘积为 {base}，EP 不再相乘")
        return None
    dims["dp"] = dims["replicate"] * dims["shard"]
    result["mesh"] = dims

    # These EP constraints differ between the two upstream implementations.
    ep = dims["ep"]
    if ep == 1:
        return dims
    if mode == "slots":
        region = dims["shard"] * dims["cp"] * dims["tp"]
        if region % ep:
            issue(result, "blockers", "parallelism.expert_parallel_degree",
                  f"EP {ep} 无法整除 shard × CP × TP = {region}")
    elif mode == "samples" and not absent(result, p, "parallelism", ["expert_tensor_parallel_degree"]):
        etp = integer(p["expert_tensor_parallel_degree"], "parallelism.expert_tensor_parallel_degree")
        tp, cp = dims["tp"], dims["cp"]
        factor = cp if etp == tp else cp * tp
        if etp not in (1, tp) or ep % factor or (dims["shard"] * factor) % ep:
            issue(result, "blockers", "parallelism.expert_parallel_degree",
                  "样本配方的 EP/ETP 分组不满足 v0.2.0 的并行约束，请核对实际分支")
    return dims


def token_budget(t, p, dims, result):
    key = "num_tokens_per_microbatch_per_dp_rank"
    total_key = "num_tokens_per_train_step"
    if absent(result, t, "training", (key, total_key)):
        return
    local = integer(t[key], "training." + key)
    total = integer(t[total_key], "training." + total_key, auto=True)
    if dims["tp"] > 1 and "enable_sequence_parallel" not in p:
        issue(result, "unverified", "parallelism.enable_sequence_parallel", "无法确定序列并行切分")
    else:
        sp = boolean(p.get("enable_sequence_parallel", False), "parallelism.enable_sequence_parallel")
        factor = dims["cp"] * (dims["tp"] if sp else 1)
        if local % factor:
            issue(result, "blockers", "training." + key, f"{local} 个槽位不能按 {factor} 等分")
    if dims["pp"] > 1 and absent(result, p, "parallelism", ["num_pp_microbatches"]):
        return
    pp_micro = integer(p.get("num_pp_microbatches", 1), "parallelism.num_pp_microbatches")
    if dims["pp"] == 1:
        pp_micro = 1
    unit = local * pp_micro * dims["dp"]
    total = unit if total == -1 else total
    result["batch"].update(slots_per_group=unit, global_slots=total, pp_microbatches=pp_micro)
    if total % unit:
        issue(result, "blockers", "training." + total_key,
              f"每更新 {total} 个输入槽位，必须是每轮全组 {unit} 个槽位的整数倍")
    else:
        result["batch"]["accumulation"] = total // unit


def sample_budget(t, p, dims, result):
    if absent(result, t, "training", ("local_batch_size", "global_batch_size")):
        return
    local = integer(t["local_batch_size"], "training.local_batch_size")
    total = integer(t["global_batch_size"], "training.global_batch_size", auto=True)
    unit = local * dims["dp"]
    total = unit if total == -1 else total
    result["batch"].update(samples_per_group=unit, global_samples=total)
    if total % unit:
        issue(result, "blockers", "training.global_batch_size",
              f"全局 {total} 条不能被本地批量 × DP = {unit} 整除")
    else:
        result["batch"]["accumulation"] = total // unit
    if "seq_len" in t:
        length = integer(t["seq_len"], "training.seq_len")
        result["batch"]["nominal_slots"] = length * total
    if dims["pp"] > 1 and not absent(result, p, "parallelism", ["pipeline_parallel_microbatch_size"]):
        micro = integer(p["pipeline_parallel_microbatch_size"], "parallelism.pipeline_parallel_microbatch_size")
        if local % micro:
            issue(result, "blockers", "parallelism.pipeline_parallel_microbatch_size",
                  "单个 DP 上的 local_batch_size 无法等分为流水线微批")


def check_recipe(config, result):
    t, p = section(config, "training"), section(config, "parallelism")
    sample_keys = {"local_batch_size", "global_batch_size"}
    token_keys = {"num_tokens_per_microbatch_per_dp_rank", "num_tokens_per_train_step"}
    samples, tokens = bool(sample_keys & t.keys()), bool(token_keys & t.keys())
    if samples and tokens:
        raise ValueError("样本数和槽位数两套字段共存，请根据实际框架确认生效口径")
    mode = "samples" if samples else "slots" if tokens else "unknown"
    result["batch"] = {"mode": mode}
    check_flags(config, result)
    if mode == "unknown":
        issue(result, "unverified", "training", "无法确定样本数或 token 槽位预算")
    dims = layout(config, result, mode)
    if dims is None:
        return
    if tokens:
        token_budget(t, p, dims, result)
    if samples:
        sample_budget(t, p, dims, result)
