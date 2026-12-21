---
name: training-rl-rollout-audit
description: 核对异步强化学习的 rollout、分组、策略版本和已提交训练更新，识别重复消费、缺生产记录、未完成分组和策略滞后。
---

# 异步 RL 轨迹消费核对

训练器已恢复，但生成、奖励和消费进度可能不同。使用各端合并后的事件记录，按标识关联，无需把跨机时钟视为同一个时钟。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-rl-rollout-audit
python3 "$S/scripts/rollouts.py" "$S/examples/events.jsonl" --group-size 2 --max-lag 1 --max-uses 1
```

`produce` 代表已可用于训练的完成轨迹，带 `id/group/policy`。`consume` 只记录已提交的消费，带 `id/update/learner`。两个版本号必须在同一单调序列上，不能拿优化器步号代替版本。

## 怎么分析

1. 先确认轨迹标识的粒度。一次请求产生多个回复时给每个回复单独 ID，保存同一组标识。
2. 根据算法填组大小、允许使用次数及最大版本差。多 epoch 重放时调整上限。
3. 生产侧没有消费记录的轨迹先列为在途，只有确认窗口已结算仍应消费时才加 `--closed`。

## 交付与限制

只报事件行号、ID 和违反本次约定的项，不读取回复文本。历史窗口缺记录、奖励过滤、合法丢弃和允许跨组采样都要先对齐规则。

只有要核对已提交更新的样本身份和次数时，才使用 `training-sample-audit`。轨迹在途状态和版本差仍需生成端与消费端的独立记录。

参考 [TorchTitan 异步训练恢复讨论](https://github.com/pytorch/torchtitan/issues/4915) · [rl-consistency-analysis](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/accuracy/rl-consistency-analysis/SKILL.md)
