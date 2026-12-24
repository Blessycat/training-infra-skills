"""Evidence-conditioned tuning decisions for one capture. Presentation is separate."""
import math
from collections import Counter
import re

from .ascend import COMM_NAME
from .timeline import KEYS, status

AREAS = {"comm": "通信", "compute": "算子计算", "host": "Host 下发", "memory": "显存"}
DIRECTIONS = {"forward": "前向", "backward": "反向"}
NEAR_COPY_NS = 10_000  # Descriptive bin, never a measured wait or a speedup.


def duration(x):
    if x is None:
        return "未采集"
    if x == 0 or abs(x) >= 1:
        return f"{x:,.3f} s"
    return f"{x * 1000:,.3f} ms" if abs(x) >= .001 else f"{x * 1e6:,.3f} μs"


def measurement(report):
    """Never combine ranks into one synthetic step or average reported percentages."""
    rows = []
    source = report.get("source_kind")
    if source == "step_summary":
        rows = report["baseline"]["rows"]
        label = f"基线 {len(rows)} 步合计" + ("，候选轮另列" if report.get("candidate") else "")
    elif source == "segmented_archive":
        rows = report.get("micro_steps", [])
        label = "仅归档的完整前反向"
    elif "rank_comparison" in report:
        rs = report["rank_comparison"]["rows"]
        # Scope the screen to one observed row, while retaining every rank below.
        slow = max(rs, key=lambda r: r["duration_s"])
        rows = [slow]
        label = f'跨卡中 Stage 最长的 Rank {slow["rank"]}，不推断慢因'
    else:
        metrics = report.get("metrics") or {}
        if not all(isinstance(metrics.get(k, {}).get("seconds"), (int, float)) for k in KEYS):
            return {}, "无完整设备三轨"
        rows = [{k: metrics[k]["seconds"] for k in KEYS}]
        label = {"capture": "采集窗口", "optimizer-step": "已核对的优化器步",
                 "micro-step": "微步窗口", "training-window": "训练窗口"}.get(
                     report.get("window", {}).get("scope"), "设备窗口")
    # Sum integer nanoseconds to preserve the 3/10/20-percent boundaries.
    times = {k: sum(round(r[k] * 1e9) for r in rows) for k in KEYS}
    total = sum(times.values())
    if not total or not math.isfinite(total) or min(times.values()) < 0:
        return {}, "三轨数据不足"
    return {k: {"s": v / 1e9, "pct": v * 100 / total, "status": status(k, v * 100 / total)}
            for k, v in times.items()}, label


def section(state, summary, next_check, validate, features, action=None, setting=None):
    return dict(state=state, summary=summary, check=next_check, validate=validate,
                features=features, action=action, setting=setting)


def screen(m, key):
    return m.get(key, {}).get("status")


def assignment(bucket, ctx):
    matches = [r for r in ctx.get("business", [])
               if all(k not in r or r[k] == bucket.get(k)
                      for k in ("group", "op", "elements", "dtype"))]
    if len(matches) == 1:
        return matches[0]["kind"], matches[0]["label"]
    kind = bucket.get("context_kind")
    if kind == "gradient":
        return kind, "梯度累积中的归约"
    if kind == "optimizer":
        return kind, "优化器窗口中的通信"
    if kind == "fsdp":
        return kind, "FSDP 作用域"
    if bucket.get("route_prior_count"):
        return "candidate", "同域有路由前序，待核实"
    return "unknown", bucket.get("context") or "用途待核实"


def communication_rows(report, ctx):
    detail = report.get("communication", {}).get("buckets", [])
    if detail:
        rows = [dict(r) for r in detail]
    else:
        # Compatibility with older reports. A single *combination* does not
        # establish per-instance exclusivity or membership of an individual call.
        lookup = {(g["group"], o["name"]): o for g in report.get("communication_groups", [])
                  for o in g.get("operations", [])}
        rows = []
        for r in report.get("attribution", {}).get("buckets", []):
            members = r["members"]
            if len(members) == 1:
                a = members[0]
                op = lookup.get((a["group"], a["op"]), {})
                rows.append(dict(group=a["group"], op=a["op"], count=op.get("count"),
                                 combination_s=r["seconds"]))
    labels = {g["group"]: g.get("label") for g in report.get("communication_groups", [])}
    for row in rows:
        kind, title = assignment(row, ctx)
        label = labels.get(row.get("group"))
        if kind == "unknown" and label and label != "未确认用途":
            title = label + " 组 · 操作用途待核实"
        row.update(role=kind, business=title)
    return sorted(rows, key=lambda r: (r.get("only_s", r.get("combination_s", 0)) or 0,
                                       r.get("uncovered_s") or 0), reverse=True)


def prefetch(report):
    fs = report.get("fsdp2", {})
    out = {}
    for side in DIRECTIONS:
        items = [r for r in fs.get("events", []) if r.get("kind") == "AG" and r.get("module")
                 and not r.get("clipped") and (r.get("prefetch") or r.get("phase")) == side]
        active = [r for r in items if r.get("prefetch") == side]
        close = [r for r in active if r.get("copy_gap_ns") is not None
                 and 0 <= r["copy_gap_ns"] <= NEAR_COPY_NS and r.get("exclusive_tail_ns", 0) > 0]
        close_ids = {id(r) for r in close}
        candidates = sorted((r for r in active if r.get("exclusive_ns", 0) > 0),
                            key=lambda r: (id(r) in close_ids, r.get("exclusive_tail_ns", 0),
                                           r["exclusive_ns"]), reverse=True)
        out[side] = dict(
            linked=len(items), count=len(active),
            pairs=sum(r.get("copy_gap_ns") is not None for r in active),
            close=len(close), close_modules=len({r["module"] for r in close}),
            tail_s=sum(r["exclusive_tail_ns"] for r in close) / 1e9,
            ready_s=sum(r.get("exclusive_ns", 0) for r in items) / 1e9,
            examples=[{k: r.get(k) for k in ("module", "op", "host_micro", "exclusive_ns",
                                              "exclusive_tail_ns", "copy_gap_ns")}
                      for r in candidates[:3]],
            **{k[:-3] + "_s": sum(r.get(k, 0) for r in active) / 1e9
               for k in ("compute_overlap_ns", "shared_exposed_ns", "exclusive_ns")})
    return out


def business_totals(rows):
    """Sum only disjoint solo intervals. Retain separate payloads and unknown scopes."""
    merged = {}
    for r in rows:
        if not r.get("only_s"):
            continue
        key = tuple(r.get(k) for k in ("role", "business", "group", "op", "elements", "dtype"))
        b = merged.setdefault(key, dict(r, count=0, only_s=0, phase_only_s=Counter()))
        b["count"] += r.get("count") or 0
        b["only_s"] += r["only_s"]
        b["phase_only_s"].update(r.get("phase_only_s", {}))
    return sorted(merged.values(), key=lambda b: -b["only_s"])


def communication(report, ctx, m, rows, pf):
    flag = screen(m, "uncovered_communication")
    high = flag == "attention"
    states = {"attention": "暴露偏高", "observe": "观察区间", "good": "参考范围内"}
    state = states.get(flag, "缺设备轨道")
    focus = business_totals(rows)
    leading = next((r for r in focus or rows if (r.get("only_s") or r.get("combination_s") or 0) > 0), None)
    checks = {
        "gradient": "按同层、同序号对齐梯度就绪、提交与完成。先排除晚到卡，再单测小梯度合桶或累积边界同步，复核平均、缩放与裁剪顺序。",
        "route": "对齐直方图就绪与路由首次消费。核对各专家 token 数。若有独立工作再后移等待，重算复用需验证路由与随机状态。",
        "cp": "对齐序列重排、Ring 交换和 Attention 依赖，核对局部序列长度、Head 整除及通信覆盖。",
        "ep": "比较各卡实际收发 token、专家映射、dispatch、专家计算和 combine 的结束时刻。",
        "fsdp": "对齐参数就绪、首次消费与梯度依赖，检查模块粒度、重分片和重计算。",
        "candidate": "核对路由直方图的形状、调用源码和首次消费点，区分计数交换、token 分发与参数聚合。",
        "optimizer": "核对梯度裁剪、全局范数、更新、参数换出与同步日志的具体依赖。",
    }
    check = "核对建组代码与框架连接，按同组同序号比对各卡就绪、提交、完成和首个消费者。"
    summary = "先补齐未掩盖通信和计算重叠的同一时间窗口。"
    if flag:
        summary = "没有可单独归属的通信，先核对并发组合与未关联区间。" if high else "当前窗口不优先扩大预取或切换并行策略。"
    if leading and high:
        typ = "独占" if "only_s" in leading else "单一组合"
        value = leading.get("only_s", leading.get("combination_s"))
        summary = f'{leading["business"]} · {leading["group"]} / {leading["op"]}，{typ} {duration(value)}。'
        if focus:
            cover = sum(x["only_s"] for x in focus[:2])
            fraction = cover * 100 / m["uncovered_communication"]["s"]
            labels = [x["business"] if x["role"] != "unknown" else f'{x["group"]} / {x["op"]}（用途待核实）'
                      for x in focus[:2]]
            summary = (f'未掩盖通信 {duration(m["uncovered_communication"]["s"])}。'
                       + "、".join(labels) + f"独占 {duration(cover)}，占通信暴露的 {fraction:.2f}%。")
        check = " ".join(dict.fromkeys(checks.get(x["role"], check) for x in (focus[:2] or [leading])))
    choices = []
    actions = []
    for side, label in DIRECTIONS.items():
        p = pf[side]
        depth = ctx.get(side + "_depth")
        feature = "FSDP " + label + "预取"
        why = f'完整关联 AG {p["linked"]} 次，其中预取 {p["count"]} 次。'
        if depth is not None:
            why += f"配置深度 {depth}。"
        decision = "暂缓"
        if not p["linked"]:
            why += "缺少已关联的参数聚合。"
        elif not high or not p["ready_s"]:
            why += "未见需要优先处理的独占参数聚合。"
        elif not p["close"]:
            decision = "核验"
            why += "检查模块粒度、预取发起点与实际需求。还缺末端阻塞证据。"
            if depth == 0 and not p["count"]:
                why += "若需求被参数阻塞且显存充足，单试深度 1。"
        elif depth is None or depth == 0:
            decision = "核验"
            why += "有拷出紧邻独占尾部。核实当前深度及手动或隐式预取路径。"
        elif ctx.get("free_memory_ok") is False or ctx.get("oom") or ctx.get("memory_limited"):
            why += "显存约束下先调整模块粒度与预取时序。"
        elif p["close_modules"] < 2:
            decision = "核验"
            why += "线索仅见于单一模块。先排查首层启动、局部依赖和跨步复现。"
        elif depth >= 2:
            why += "已多层预取。先查并发竞争、缓存占用及过早聚合，不自动继续加深。"
        else:
            decision = "条件试验"
            why += f'{p["close"]} 次拷出紧邻独占尾部。核实首次消费与峰值余量后，单试深度 2。'
            setting = {"mindspeed": f"--parallel.num_to_{side}_prefetch 2",
                       "torchturbo": f"--tt_{side}_prefetch_depth 2"}.get(ctx.get("backend"))
            actions.append((p["tail_s"], f"{label}预取深度 1 → 2", setting))
        choices.append((feature, decision, why))
    features = ctx.get("features", {})
    ep = [r for r in rows if r["role"] == "ep" and "alltoall" in r["op"].lower().replace("_", "")
          and (r.get("only_s") or r.get("combination_s") or 0) > 0]
    for name, key, need, why in [
        ("Fused Dispatcher", "fused_dispatcher", "ep_fragmented", "分发与合并存在可融合的分散操作"),
        ("EP MC2", "mc2", "ep_gemm_heavy", "专家矩阵乘与 AllToAll 同时偏重，并已核对算子包、设备与 EP 整除")]:
        decision = "暂缓"
        if features.get(key):
            why = "已启用，核对融合核内的数据交换和专家负载。"
            decision = "保留"
        elif not high or not ep:
            why = "缺少已确认 EP token 交换的独占暴露。融合核内部通信需另行拆解。"
        elif ctx.get("expert_imbalance"):
            why = "已见专家负载偏斜，先处理 token 分布。"
        elif ctx.get(need) and features.get(key) is False and ctx.get("expert_imbalance") is False:
            decision = "条件试验"
            why = "确认适配后单测。要求" + why + "。"
            setting = "--parallel.ep_dispatcher " + ("fused" if key == "fused_dispatcher" else "mc2")
            actions.append((sum(r.get("only_s", r.get("combination_s", 0)) for r in ep),
                            "单测 " + name, setting if ctx.get("backend") == "mindspeed" else None))
        else:
            why = "先核实是否已启用、专家均衡和适配条件。应满足" + why + "。"
        choices.append((name, decision, why))
    if ep:
        choices.append(("EP 规模与专家负载", "核验",
                        "先核对每专家 token、容量、专家数整除与组内拓扑，分别统计 dispatch、GEMM 和 combine。"))
    if any(x["role"] == "cp" for x in rows):
        choices.append(("CP-Ulysses / Ring", "核验",
                        "确认长序列 Attention 压力，Ulysses 要求 Head 数可整除 CP。Ring 检查局部长度、固定序列切分和 KV 交换覆盖。"))
    choices.append(("并行组与拓扑", "核验" if high else "暂缓",
                    "同通信算法和消息大小下，先区分各卡到达差、调度与有效带宽，再评估拓扑和并行度。"))
    _, action, setting = max(actions, key=lambda x: x[0]) if actions else (0, None, None)
    if action and "预取深度" in action:
        chosen_side = next(side for side, label in DIRECTIONS.items() if action.startswith(label))
        p = pf[chosen_side]
        summary += (f'另有 {p["close_modules"]} 个模块出现 {p["close"]} 次参数聚合独占尾段紧邻拷出。'
                    "预取试验只针对参数准备，先核实首次消费和显存余量。")
    return section(state, summary, check,
                   "同层首个消费者提前、未掩盖通信下降且无等待转移。核对峰值显存、精度和稳态更新。",
                   choices, action, setting)



def operators(report):
    detailed = report.get("workload", {}).get("operators", [])
    fallback = [r for r in report.get("top_device_tasks", []) if r.get("category") == "compute"]
    result = []
    for r in detailed or fallback:
        if not r.get("name") or COMM_NAME.search(r["name"]) or not r.get("union_s"):
            continue
        mean = (r.get("sum_s") or 0) * 1e3 / r["count"] if r.get("count") else None
        result.append(dict(r, mean_ms=r.get("mean_ms", mean)))
    return sorted(result, key=lambda r: -r["union_s"])


def compute(ctx, ops):
    selected = ctx.get("op_verified")
    head = next((op for op in ops if op["name"] == selected), None) if selected else None
    if selected and not head:
        raise ValueError("op_verified must be a measured compute task in this window")
    head = head or (ops[0] if ops else {})
    name = head.get("name", "")
    state = "效率受限已核实" if ctx.get("compute_limited") else ("热点待验证" if name else "缺少算子明细")
    if ctx.get("compute_limited") is False:
        state = "对照未见受限"
    summary = (f'{name} 共 {head.get("count", "未知")} 次，设备时间并集 {duration(head["union_s"])}。'
               if head else "缺少可定位的非通信设备任务。计算占比没有固定的瓶颈阈值。")
    if ctx.get("op_path"):
        summary += f'候选调用点为{ctx["op_path"]}，需复核源码和调用标记。'
    check = "用 Operator 和 Kernel 记录核对调用次数、形状、类型和代码位置。对照同设备同形状基准、利用率、搬运和空隙。"
    choices, action, setting = [], None, None
    match = re.sub("[^a-z0-9]", "", name.lower())
    settings = ctx.get("features", {})
    flags = {"flash_attention": "use_flash_attn", "rmsnorm": "use_fused_rmsnorm",
             "rope": "use_fused_rotary_pos_emb", "grouped_matmul": "moe_grouped_gemm"}
    for label, key, pattern, condition, fused in [
        ("模型专用融合", "model_fusion", r"sparse|indexer|mhc|gdn|sort|index",
         "核实模型适配与前后处理开销，优先减少重复索引和中间读写。", r"fused|sparseflash|lightningindexer"),
        ("Flash Attention", "flash_attention", "attention|flash|softmax|attn",
         "核对 QK、Softmax、AV 调用链和 mask、变长、Head 维度。", "flashattention|flashmla|fusionattention"),
        ("Fused RMSNorm", "rmsnorm", "rmsnorm|rsqrt",
         "定位归一化小算子链，核实 epsilon、类型和反向实现。", "fusedrmsnorm|addrmsnorm"),
        ("Fused RoPE", "rope", "rope|rotary|rotatehalf",
         "核对旋转维度、位置、布局和正逆变体。", "fusedrope|rotaryposembedding"),
        ("MoE GroupedMatMul", "grouped_matmul", "matmul|gemm|moe",
         "确认多本地专家、小矩阵碎片及各卡 token 分布。", "groupedmatmul|groupedgemm|megamoe"),
    ]:
        known = settings.get(key)
        if known:
            decision, why = "保留", "本轮已启用。检查融合核内外的热点与回退路径。"
        elif not re.search(pattern, match):
            decision, why = "暂缓", "当前目标未指向该路径。" + condition
        elif re.search(fused, match):
            decision, why = "核验", "已见融合任务迹象，先核实有效配置与回退。" + condition
        elif key == "grouped_matmul" and (not ctx.get("ep_fragmented") or ctx.get("expert_imbalance") is not False):
            decision, why = "核验", "不能从单个 GEMM 推断专家分布。" + condition
        elif known is False and selected and ctx.get("compute_limited") is not False:
            decision, why = "条件试验", "已核实热点，当前未启用。" + condition
            if not action:
                action = "单测 " + label
                if ctx.get("backend") == "mindspeed" and key in flags:
                    setting = "--optimization." + flags[key] + " true"
        else:
            decision, why = "核验", "先核对实际实现和配置。" + condition
        choices.append((label, decision, why))
    if re.search(r"dispatch|combine|tokenpermute", match):
        decision = "保留" if settings.get("fused_dispatcher") else "核验"
        choices.append(("Fused Dispatcher", decision, "核实是否为分散的 MoE 路由操作及专家均衡。通信与计算需一起复测。"))
    if re.search(r"(^|aclnn|aten)sort", match):
        check = "核实排序键和哨兵的取值、排序稳定性及是否使用返回下标。按输入形状做等价替换对照，包含转换开销。"
        if selected and ctx.get("bounded_sort") and ctx.get("compute_limited") is not False:
            action = "单测受保护的 FP32 排序"
            choices.insert(0, ("有界整数排序", "条件试验",
                               "只消费排序值且键与哨兵均在 [0, 2²⁴] 时，可转 FP32 排序再还原。超界保留整数路径，核对每个索引与实际执行单元。"))
        elif ctx.get("compute_limited") is not False:
            choices.insert(0, ("有界整数排序", "核验",
                               "先查整数输入、哨兵、下标使用和每次调用的范围保护。只消费排序值且所有键均在 [0, 2²⁴] 时才可对照 FP32 路径，超界保留原实现。"))
    elif any(x in match for x in ("transdata", "transpose", "memcpy", "contiguous", "cast")):
        check = "回溯输入布局、连续性和重复类型转换，定位调用方后比较一次整理布局与反复转换的总开销。"
        choices.insert(0, ("格式与搬运", "核验", "检查多余 TransData、转置、细碎拷贝与不必要的跨设备往返。"))
        if selected and ctx.get("compute_limited") is not False:
            action = "单测消除重复格式转换或合并搬运"
    return section(state, summary, check, "同形状比较 Kernel 数和总耗时，核对索引、梯度、loss、峰值和有效吞吐。", choices, action, setting)


def host(report, ctx, m):
    work = report.get("workload", {})
    flag = screen(m, "free")
    state = {"attention": "空闲偏高", "good": "参考范围内"}.get(flag, "缺设备轨道")
    leader = next(iter(work.get("next_tasks", [])), None)
    summary = ("缺少唯一关联的后继任务。需从设备空闲结束点追踪 Runtime 下发。"
               if not leader else f'{leader["count"]} 段空闲结束时启动 {leader["name"]}，这些区间共 {duration(leader["free_s"])}。')
    check = "联合核对 HostToDevice 连线、CPU/PyTorch 和 Runtime 轨迹，检查队列耗尽、同步、日志、GC、清理缓存及 NUMA 争用。"
    high = flag == "attention"
    action, setting = None, None
    q = ctx.get("task_queue")
    selected = ctx.get("host_verified_api")
    api = next((x for x in work.get("apis", []) if x["name"] == selected and x["free_s"] > 0), None)
    if selected and not api:
        raise ValueError("host_verified_api must intersect Free in this window")
    cause = ctx.get("host_cause")
    if high and not cause:
        overlapping = api or next((x for x in work.get("apis", []) if x["free_s"] > 0
                                   and not x["name"].startswith(("ProfilerStep", "Forward#",
                                       "autograd::engine::", "CheckpointFunction", "Optimizer.step"))), None)
        if overlapping:
            check = (f'从 {overlapping["name"]} 与空闲相交的 {duration(overlapping["free_s"])} 入手，'
                     "核对相交线程、首次入队与后继设备任务的因果连接。分开测量同步、注册、调度和实际计算。")
    if high and api and ctx.get("host_probe") in ("sync", "small_ops", "scheduling") and not cause:
        issue = dict(sync="同步点与设备依赖", small_ops="小算子调用次数及入队间隔",
                     scheduling="线程调度、争用与 NUMA 迁移")[ctx["host_probe"]]
        check = f'在 {ctx.get("host_region", selected)} 测量{issue}，与首个设备任务的下发和空闲结束点对齐。'
    if high and api and ctx.get("host_probe") == "registration" and not cause:
        region = ctx.get("host_region") or "算子加载和注册查询"
        check = (f'{selected} 与 Free 相交 {duration(api["free_s"])}。在首次入队前分别计时{region}，'
                 "再与队列等待、线程调度比较。尚无内部计时，缓存方案只在重复查询确实阻塞时试验。")
    if high and cause == "registration" and api:
        check = f"对 {selected} 的首次入队前区间加标记，分离加载、注册查询和线程等待。"
        if ctx.get("ops_cached") is False:
            action = "仅缓存成功的算子注册查询结果"
    queue = ("档位未核实。" if q is None else f"当前档位 {q}。")
    if ctx.get("launch_blocking") is True:
        queue += "ASCEND_LAUNCH_BLOCKING=1 会关闭任务队列，先核实调试同步需求。"
    elif q == 2:
        queue += "已使用档位 2，检查入队前开销和设备反压。"
    elif ctx.get("oom") or ctx.get("memory_limited") or ctx.get("free_memory_ok") is False:
        queue += "当前显存受约束，暂缓扩大队列并发。"
    elif high and ctx.get("queue_starved") and q is not None and ctx.get("launch_blocking") is False:
        queue += "已核实下发不足和非阻塞配置，观察峰值显存。"
        if not action:
            action, setting = "单测任务队列档位 2", "TASK_QUEUE_ENABLE=2"
    else:
        queue += "核对队列是否耗尽、阻塞开关与显存余量后，再考虑 TASK_QUEUE_ENABLE=2。"
    bind = high and ctx.get("cpu_contention") and ctx.get("cpu_affinity") is False
    if bind and not action:
        action = "按 NUMA 拓扑单测 CPU 绑核"
    if high and api and cause in ("sync", "small_ops") and not action:
        action = ("合并阻塞的同步调用" if cause == "sync" else "融合重复小算子") + " · " + selected
    features = [
        ("任务队列", "条件试验" if setting else "核验", queue),
        ("CPU 绑核", "条件试验" if bind else "核验",
         ("已启用，核对线程迁移与绑核范围。" if ctx.get("cpu_affinity") else
          "先核实抢核和跨 NUMA 访问，按进程与设备拓扑选择 CPU_AFFINITY_CONF。")),
        ("减少 CPU 工作", "条件试验" if cause == "registration" and action and api and ctx.get("ops_cached") is False else "核验",
         "仅在重复加载或注册查询阻塞入队时缓存成功结果。失败保留重试，区分设备与实现。"),
        ("同步与小算子融合", "条件试验" if high and api and cause in ("sync", "small_ops") else ("核验" if high else "暂缓"),
         "沿实际后继依赖检查标量读取、逐次搬运与小算子。若已定位阻塞点，再批量提交或融合。")]
    return section(state, summary, check, "核对首个任务的提交、Free 分布与稳态更新，确认等待没有转移到其他线程或设备。", features, action, setting)


def memory(ctx):
    limit = ctx.get("oom") or ctx.get("memory_limited")
    peak = ctx.get("memory_peak_gib")
    state = "已观察到 OOM" if ctx.get("oom") else ("显存受限" if limit else
            ("未见容量限制" if ctx.get("memory_limited") is False else
             ("缺少峰值" if peak is None else "需核对峰值来源")))
    src, enabled = ctx.get("memory_source"), ctx.get("features", {})
    sources = dict(logits="输出层 logits", activation="激活", experts="专家参数",
                   parameters="参数和梯度", optimizer="优化器状态")
    summary = ("峰值主导项为" + sources[src] + "。" if src else "不能用 Free、重计算或换出开关推断峰值来源。")
    check = "独立记录各卡各阶段 allocated、reserved 同时刻值与峰值、存活张量和 H2D/D2H。核对分配失败及碎片，另做无采集测速。"
    choices, action, setting = [], None, None
    for name, key, relevant, reason in [
        ("ChunkLoss / 融合", "chunk_loss", ("logits",), "核对 LM Head、分块损失入口和权重共享。MindSpeed 26.1.0 的 ChunkLoss 入口限预训练。"),
        ("CP-Ulysses / Ring", "cp", ("activation",), "先确认长序列 Attention 激活占主导，再查 Head 或序列整除、融合 Attention 和新增通信。"),
        ("EP / EP 内 FSDP", "ep_fsdp", ("experts",), "按专家数及网格整除条件核对 EP 和专家分片，比较新增聚合与归约。"),
        ("FSDP 分片", "shard", ("parameters",), "核对参数、梯度与分片组，检查聚合峰值及模块粒度。"),
        ("激活重计算", "recompute", ("activation",), "对比逐层激活峰值与额外反向计算，按模块选择范围。"),
        ("异步激活卸载", "async_offload", ("activation",), "重计算后仍不足，且主存、带宽和预取窗口允许时，再检查拷贝覆盖。"),
        ("Swap Optimizer", "swap", ("optimizer",), "先核实状态占用、主存余量和更新耗时，复查换入换出与保存恢复。"),
    ]:
        current = ctx.get("cp", 0) > 1 if key == "cp" else enabled.get(key)
        decision = "保留" if current else "暂缓"
        if current:
            reason = "已启用。" + reason
        if limit and src in relevant:
            decision = "复核范围" if current else "按需验证"
            supported = not (key == "chunk_loss" and ctx.get("backend") == "mindspeed"
                             and ctx.get("stage") != "pt")
            if not supported:
                decision = "入口待核实"
            elif key == "cp":
                decision = "核验兼容性"
            elif current is False and not action:
                action = "验证 " + name
                if key == "chunk_loss" and ctx.get("backend") == "mindspeed":
                    setting = "--optimization.chunk_loss_size 1024"
                if key == "async_offload" and not enabled.get("recompute"):
                    action = None
            elif current is None:
                reason = "当前开关未知。" + reason
        choices.append((name, decision, reason))
    if not limit and peak is None:
        summary += " 加深预取或扩大下发并发前，需先确认额外显存余量。"
    if ctx.get("backend") == "torchturbo" and peak is None:
        check += " 若当前版本支持独立快照，可单独使用 --tt_profiling false --tt_memory_snapshot_steps 2，先核实输出范围。"
    return section(state, summary, check, "同批次比较峰值、预留、拷贝和吞吐，保持精度与可恢复性。", choices, action, setting)


def assess(report, context=None):
    """Rebuild decisions from measurements. Never reuse a prior report's prose."""
    ctx = context or {}
    metrics, scope = measurement(report)
    pf = prefetch(report)
    comm = communication_rows(report, ctx)
    ops = operators(report)
    areas = dict(comm=communication(report, ctx, metrics, comm, pf), compute=compute(ctx, ops),
                 host=host(report, ctx, metrics), memory=memory(ctx))
    if report.get("memory", {}).get("peaks") and areas["memory"]["state"] == "缺少峰值":
        areas["memory"]["state"] = "仅有组件采样"
    if ctx.get("oom") or ctx.get("memory_limited"):
        primary = "memory"
    elif ctx.get("compute_limited"):
        primary = "compute"
    else:
        # Rank screening candidates by non-overlapping time, never by event sums.
        candidates = [(metrics[k]["s"], a) for k, a in
                      [("uncovered_communication", "comm"), ("free", "host")]
                      if screen(metrics, k) == "attention"]
        primary = max(candidates)[1] if candidates else None
    if primary:
        headline = ("显存限制需优先处理" if primary == "memory" else
                    "优先核查" + AREAS[primary] + "瓶颈")
        focus = areas[primary]
        conclusion = focus["summary"]
    else:
        headline = "尚无足够证据确定主瓶颈"
        conclusion = ("先核对稳态基线、计算效率与峰值显存。"
                      if metrics else "缺少完整设备轨道，当前只报告可以核实的部分。")
    if primary == "host":
        headline = "优先核查 Host 下发瓶颈"
    if ctx.get("compute_limited") and primary == "compute":
        headline = "计算效率受限，优先检查算子路径"
    tips = {"comm": "核对通信依赖", "compute": "核对输入和执行效率",
            "host": "检查空闲与下发", "memory": "核对峰值来源"}
    if not metrics:
        tips.update(comm="需补设备通信轨", host="需补设备空闲轨")
    if any(item[0] == "有界整数排序" for item in areas["compute"]["features"]):
        tips["compute"] = "核对排序键、哨兵和下标"
    if ctx.get("host_probe") == "registration" and screen(metrics, "free") == "attention":
        tips["host"] = "计时入队前的注册查询"
    if areas["memory"]["state"] == "缺少峰值":
        tips["memory"] = "先采显存快照"
    for k, row in areas.items():
        row["tip"] = row["action"] or tips[k]
    return dict(primary=primary, headline=headline, summary=conclusion, scope=scope,
                business=business_totals(comm),
                metrics=metrics, areas=areas, prefetch=pf, operators=ops, communications=comm)

