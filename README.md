# training-infra-skills

**训练 Infra 工程师的 Skill 工具箱**

凌晨两点，Rank 0 报通信超时。约 16 秒前，Rank 1 已经显存耗尽。重启后，权重能加载，loss 看起来正常，每步有效 token 也没变。训练接上了吗？

对照下一次更新，连续运行读到的是 `A B C D`，恢复后却是 `A B C C`。这时该看采样器的游标。换通信参数解决不了漏读的样本。

[按问题找工具](skills/README.md) · [看一次故障排查](workflows/recovery.md) · [看一次优化验收](workflows/experiment.md) · [何时接着用 msagent](catalog/msagent.md)

## 先跑一次

在仓库根目录执行。示例用合成数据，Python 3.9+ 标准库即可，不需要训练框架或加速卡。读取 TOML 需要 Python 3.11+。

```bash
python3 examples/recovery.py
python3 examples/recovery.py --missing-rank
python3 examples/recovery.py --fixed
```

第一条会定位多读的 C 和少读的 D。第二条拿掉 Rank 1 的日志，这时不能再断言谁先出错。第三条模拟修复游标，检查恢复后的第一次更新。

## 我手里有这些材料，先查什么？

仓库有 **23 个专项 Skill 和 1 个选工具的入口**。每个都能单独安装。知道要查什么，点表中的链接就能看到输入格式、命令和结果怎么读。

| 工作 | 常见问题 | 从这里开始 |
| --- | --- | --- |
| 开跑与资源 | 申请 16 卡却起了 128 个进程，哪里多起了一层？ | [Slurm 与 torchrun](skills/training-launch-audit/SKILL.md) · [配方和短训](skills/training-preflight/SKILL.md) · [排队和首步](skills/training-startup-timeline/SKILL.md) · [权重分片](skills/training-checkpoint-audit/SKILL.md) |
| 样本与 RL 数据 | 换了 DP、packing 或 rollout 策略，实际训练了什么？ | [样本守恒](skills/training-sample-audit/SKILL.md) · [跨文档标签](skills/training-packing-check/SKILL.md) · [轨迹消费](skills/training-rl-rollout-audit/SKILL.md) |
| 数值与收敛 | 梯度哪一步开始异常？前向一致，反向呢？ | [尖刺定位](skills/training-loss-spike/SKILL.md) · [张量和更新比对](skills/training-numerics-diff/SKILL.md) |
| 故障与续训 | 集体超时谁先报错？恢复后会多做一次更新吗？ | [Rank 日志](skills/training-failure-triage/SKILL.md) · [Flight Recorder](skills/training-collective-check/SKILL.md) · [断点恢复](skills/training-resume-check/SKILL.md) |
| 性能与集群 | 有一张卡通信特别短，为什么全组反而变慢？ | [快慢卡](skills/training-rank-skew/SKILL.md) · [FSDP2 预取](skills/fsdp2-profile-analysis/SKILL.md) · [取数](skills/training-input-stalls/SKILL.md) · [内核](skills/training-kernel-hotspots/SKILL.md) · [显存](skills/training-memory-snapshot/SKILL.md) · [MoE](skills/training-moe-balance/SKILL.md) · [NCCL 基线](skills/training-nccl-sweep/SKILL.md) |
| 实验与合入 | 步时下降了，为什么每百万有效 token 更贵？ | [两轮对照](skills/training-run-compare/SKILL.md) · [扩展效率](skills/training-scaling/SKILL.md) · [长训成本](skills/training-goodput/SKILL.md) · [变更评审](skills/training-change-review/SKILL.md) |

拿不准时，用 [training-triage](skills/training-triage/SKILL.md) 描述现象。下列两次问的是同一件事，手头材料不同，第一步也不同。

```bash
python3 scripts/toolbox.py route "训练突然超时" --kind rank-logs
python3 scripts/toolbox.py route "训练突然超时" --kind flight-recorder
python3 scripts/toolbox.py list --domain performance
python3 scripts/toolbox.py demo training-moe-balance
```

也可以传 `--artifact 文件` 识别常见的表头和 JSON 字段。文件头只能提示格式。日志、sacct、Trace 等可以按各入口支持的格式读取。样本消费、路由分配、恢复摘要等需要训练端先导出约定的字段。每项附合成输入，先对照格式再分析自己的数据。

## 改完一个融合算子，吞吐提高了多少？

假设步时从 10 秒降到 8 秒。先看看每一步真正用于训练的 token 数。下面两组实验的步时完全一样，结论却相反。

```bash
S=skills/training-run-compare
E="$S/examples"
python3 "$S/scripts/compare.py" "$E/base.txt" "$E/candidate.txt" --facts "$E/facts.json"
python3 "$S/scripts/compare.py" "$E/base.txt" "$E/controlled.txt" --facts "$E/controlled.json"
```

| 合成实验 | 步时 | 每步有效 token | 实际吞吐变化 |
| --- | ---: | ---: | ---: |
| 样本也变了 | 10 → 8 秒 | 10,000 → 7,200 | **−10%**，无法归因到算子 |
| 固定工作量 | 10 → 8 秒 | 10,000 → 10,000 | **+25%**，达到示例设定的 5% 目标 |

想看曲线时，在同一个终端运行下面的命令，打开打印出的 HTML 文件。把鼠标移到数据点上，可以看到更新步、观测值和原始行号。

```bash
OUT=$(mktemp -d) &&
python3 "$S/scripts/compare.py" "$E/base.txt" "$E/candidate.txt" \
  --facts "$E/facts.json" --html > "$OUT/compare.html" &&
echo "$OUT/compare.html"
```

换成自己的日志时可以先去掉 `--facts`。脚本会给出两侧共同更新的观测值、单侧缺步和缺少的证据。日志里的 `tps` 可能是单卡统计，不能直接当作全局有效吞吐。[日志格式和验收条件](skills/training-run-compare/references/inputs.md)

**能把收益归到通信吗？** 运行下面的演示。它把训前检查、日志对比和 FSDP2 采集对齐到同一个合成实验。第二条命令拿掉对应关系，保留吞吐结果，停止逐步归因。

```bash
python3 examples/walkthrough.py
python3 examples/walkthrough.py --without-map
```

具体到某层时，AllGather 持续 13 ms，其中 8 ms 与计算重叠，2 ms 与其他通信重叠，仅 3 ms 独占。还要知道计算何时需要这批参数，才能判断等了多久。运行 `python3 scripts/toolbox.py demo fsdp2-profile-analysis` 打开打印出的 HTML 路径。[如何读自己的采集](skills/fsdp2-profile-analysis/references/commands.md)

## 给 Agent 装哪些

可以只复制 `skills/<名称>` 整个目录。也可以用安装命令先预览，再加 `--apply` 写入。遇到同名目录会停止，不会覆盖已有版本。

```bash
python3 scripts/toolbox.py install training-triage training-launch-audit --dest "$HOME/.codex/skills"
python3 scripts/toolbox.py install --domain reliability --dest .msagent/skills --grouped
```

安装后重新加载 Agent，就可以这样问。

> 用 $training-failure-triage 查这次作业。三个节点的时钟没对过，先分别列出各 Rank 第一条异常和行号。

> 用 $fsdp2-profile-analysis 查 Rank 0 的 Step 7。哪次 AllGather 有预取标记，能对应到具体模块吗？

已在使用 msagent 的项目，可以用 `python3 scripts/toolbox.py msagent --msagent-root .msagent/skills` 核对清单。[20 个可选的上游专项入口](catalog/msagent.md)单独列出。工具箱不会安装或执行它们。

真实配置、转储、轨迹 ID 和日志请保留在受控环境。共享报告前检查路径、组名、环境变量和实验标识。

[仓库结构与测试](DESIGN.md) · [外部工具与参考实践](catalog/README.md) · [GitHub Actions](https://github.com/Blessycat/training-infra-skills/actions/workflows/check.yml)
