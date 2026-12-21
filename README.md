# training-infra-skills

**训练 Infra 工程师的 Skill 工具箱**

换了一个融合算子，日志里的步时从 10 秒降到 8 秒。能在 PR 里写“吞吐提高了 25%”吗？

先看这两步各自训练了多少有效 token。如果原来每步 10,000 个，现在只剩 7,200 个，实际吞吐就从 1,000 降到了 900 token/s。步时短了，单位时间完成的工作反而少了。接下来值得查的是样本、掩码和批量。

这套工具可以帮你核对开跑条件、比较两轮实验，或者追到某一层发起的通信。三个 Skill 都可以单独使用。每个都有能在 CPU 上复现的例子。

## 从你手上的材料开始

| 想解决的问题 | 准备什么 | 直接用 |
| --- | --- | --- |
| 这份配方能开长训吗？ | 展开后的配置、卡数，已有短训记录也可带上 | [training-preflight](skills/training-preflight/SKILL.md) |
| 改动真的提速了吗？loss 从哪一步开始不同？ | 两份训练日志，判断收益时再补对照条件 | [training-run-compare](skills/training-run-compare/SKILL.md) |
| 这一步慢在哪里？哪一层在预取？ | 昇腾 Profiler 导出、整步 CSV 或 PyTorch Trace | [fsdp2-profile-analysis](skills/fsdp2-profile-analysis/SKILL.md) |

## 用两份日志试一下

在仓库根目录运行。仅用 Python 3.9+ 标准库，无需安装 PyTorch 或连接训练集群。读取 TOML 需要 Python 3.11+。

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

## 另外两个常见问题

**八张卡都启动了，为什么还不建议开长训？** 运行下面的示例。配置里有两份独立的数据分片，其中一份首批样本的训练目标全部被忽略。脚本会指出是哪一份。修正后再看短训记录，确认目标路径执行、参数更新、显存和保存情况。[短训核对表](skills/training-preflight/references/checks.md)

```bash
python3 skills/training-preflight/examples/demo.py
```

**AllGather 跑了 13 ms，这一层就等了 13 ms 吗？** 打开下面命令打印出的 HTML。合成样例中 `layers.1` 的这次聚合有 8 ms 与计算重叠，2 ms 与别的通信共享，只剩 3 ms 独占。还要知道计算何时真的需要参数，才能讨论等待。逐层分析需要设备事件和对应的框架标记。[如何读自己的采集](skills/fsdp2-profile-analysis/references/commands.md)

```bash
python3 skills/fsdp2-profile-analysis/examples/make_demo.py --report
```

## 让三个工具一起回答一个问题

一次优化后，全局吞吐上升了。能归功于通信吗？下面的演示用同一个合成案例串起训前检查、实验对比和采集分析。第二条命令拿掉更新与 profiler Step 的对应关系，观察分析停在哪里。

```bash
python3 examples/walkthrough.py
python3 examples/walkthrough.py --without-map
```

[从长训准备到优化验收](workflows/experiment.md) · [发生超时、数值异常或恢复问题时](workflows/recovery.md) · [按输入选用外部工具](catalog/README.md)

## 在 Codex 里用

选需要的 Skill，将 `skills/` 下对应的**整个子目录**放进 `~/.codex/skills/`。例如安装后应存在 `~/.codex/skills/training-run-compare/SKILL.md`。重新加载后，给出实际文件和想做的判断。

> 用 $training-preflight 检查这份 8 卡配置。为什么全局批量和我预期的不一样？只看现有材料。

> 用 $training-run-compare 比较这两轮日志。第 30 步附近重启过，先帮我区分重试，再看吞吐和 loss。

> 用 $fsdp2-profile-analysis 看 Rank 0 的 Step 7。哪些 AllGather 是预取发起的，能追到具体模块吗？

分析脚本只读输入。请把真实配置、日志、采集和生成的报告留在受控目录，分享前检查路径、组名和实验标识。

[仓库结构和测试](DESIGN.md) · [在 GitHub 上看回归检查](https://github.com/Blessycat/training-infra-skills/actions/workflows/check.yml)
