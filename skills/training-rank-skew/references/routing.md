# MoE 路由决策与慢步对照

已有逐专家统计时用 `--expert-log <计数文件>`，可单独执行。旧版逐专家 CSV 另给 `--experts`、`--ep`，详见[计数校验](../scripts/balance.py)。

没有计数时，在已授权短训的路由决策处使用[采集上下文](../scripts/capture_router.py)。`with routing_log(new_path, owners=expert_to_ep_rank) as emit:` 内调用 `emit(topk_indices, step=step, layer=layer_id, group=group_id, accepted=mask)`。输入是本次完整观测的二维专家索引和可选接收掩码。采集器只写每位专家的次数，未记录的丢弃量保持未知。单源计数只说明该源的决策分布。

只有在 EP 局部编号到全局进程映射已确认、路由步与采集步一一对应时，才加 `--ep-ranks <按局部编号排列的全局编号> --aligned-steps`。专家峰均比与慢步同现是复核线索，不能直接确定因果。
