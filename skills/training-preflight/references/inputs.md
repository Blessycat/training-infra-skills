# 专项配方复核与可选记录

日常分析请从[工程入口](../scripts/project.py)直接传入工程和原始日志。以下内容只适用于独立的 `preflight.py` 及已有的自动化证据记录。无需为日常分析制作证据文件。

## 跨框架固定样本批量

不传配置文件时，`--world-size` 是总进程数，`--data-replicas` 是独立消费数据的副本数。每个副本应由相同数量的进程组成。`--micro-batch-size` 是每副本一次微批的样本数，`--accumulation-steps` 是每次更新累积的微批数。`--global-batch-size` 是可选的全局声明值。所有数量为正整数。计算结果见 `batch.global_samples`。

这条路径不推断并行网格、不读取框架配置，不支持 `--evidence`。下文的配置解析、设备假设与短训证据字段只适用于对应的 TorchTitan 实现。

## TorchTitan 配置文件

脚本只用 Python 3.9+ 标准库。TOML 由 Python 3.11+ 的 tomllib 读取。它不会展开环境变量、加载用户 Python、读取集群环境或执行命令。旧 TOML 未包含框架默认值或覆盖项时，先静态查清，能取得运行时导出的最终 JSON 就优先用它。

```bash
S=skills/training-preflight
python3 "$S/scripts/preflight.py" "$S/examples/slots.json" --world-size 8 --json
```

这条命令预期返回 3，因为只有配置。报告含阻塞项 `blockers`、未验证项 `unverified`、提示 `notes` 和原始配置字节的 SHA-256。CLI 参数取该作业真实的全局 Rank 总数。仅适用一进程一卡的固定拓扑。不要用节点数替代进程数。

### 支持的两种配置

公共的 `parallelism` 部分需要明确给出 `data_parallel_replicate_degree`、`data_parallel_shard_degree`、`tensor_parallel_degree`、`context_parallel_degree`、`pipeline_parallel_degree` 和 `expert_parallel_degree`。分片度为 -1 时从进程总数反推。独立 DP 是复制度乘分片度。DP × TP × CP × PP 必须等于总进程数。EP 复用已有的轴。

| 生效字段与样例 | 怎样核算一次更新 |
| --- | --- |
| [按输入槽位](../examples/slots.json) | `training.num_tokens_per_microbatch_per_dp_rank` × 独立 DP × PP 微批数。PP 为 1 时微批数固定为 1，否则用 `parallelism.num_pp_microbatches`。`training.num_tokens_per_train_step` 除以此乘积得到累积次数。TP 大于 1 时需要 `enable_sequence_parallel` 判断切分 |
| [按样本数](../examples/samples.toml) | `training.local_batch_size` × 独立 DP 是一组的样本数。用 `training.global_batch_size` 除以它得到累积次数。启用 EP 时核对 `expert_tensor_parallel_degree`，启用 PP 时核对 `pipeline_parallel_microbatch_size` |

两种模式下全局值为 -1 都表示只累积一组。按字段推断模式仅适用于[列出的实现](sources.md)。分支有自定义混合维度、动态批量、不同 EP 语义或配置同时包含两套字段时，请回到实际执行代码核对，不能用本脚本概括。

## 结合短训记录

```bash
python3 "$S/scripts/preflight.py" "$CONFIG" --world-size "$WORLD_SIZE" --evidence "$EVIDENCE" --json
```

证据文件必须为一个 JSON 对象。参考[示例构造函数](../examples/demo.py)里的 `fake_evidence`。不要用演示值填写真实作业。每一项都要能回到同一轮短训的原记录。

| 字段 | 取值 |
| --- | --- |
| `run_id`、`config_sha256`、`world_size` | 必填。运行及重试标识、该短训实际使用的配置文件摘要、实际进程数。字节或卡数不符会拒绝混用。摘要只帮助核对文件，不能证明外部覆盖项和运行时环境相同 |
| `observed_ranks`、`updates` | 全局进程编号数组，成功提交的更新次数。没有记录的进程不能补全 |
| `supervised_tokens_by_dp` | 一个代表性批次中，按独立数据分片排列的非忽略目标数。先在 CP 内合并分段，避免重复计算 TP 和 PP 的副本。不能直接填所有物理 Rank 的本地计数 |
| `assets_loaded`、`path_verified`、`finite`、`parameters_updated` | 加载正确资产、目标实现实际执行、数值有限、目标参数确实更新。各自给出 JSON 布尔值 |
| `checkpoint_written`、`masks_checked` | 确认保存产物写出，核查当前损失定义下的目标、掩码和有效计数 |
| `peak_gib`、`budget_gib` | 同口径的全卡最大显存和本次预算，单位 GiB |

未知的非必填项直接省略。`false` 表示有失败证据。`checks_passed` 仅针对这批输入、这段短训和已列出的规则。换数据、配置、规模或设备后应重新验证。
