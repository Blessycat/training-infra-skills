---
name: training-startup-timeline
description: 拆解排队、资源就绪、进程启动、首批数据和首次优化器更新的等待，用 Slurm sacct 或应用时间记录区分排队与占卡空等。
---

# 提交到首次更新耗时拆解

同事说新作业启动很慢，先把未分配资源的排队和已经占卡的准备时间拆开。一次只比较一个明确的作业尝试，不能跨重试拼时间轴。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-startup-timeline
python3 "$S/scripts/startup.py" "$S/examples/accounting.txt" --job 42 --devices 8
```

支持逗号 CSV 或带表头的 `sacct -P` 竖线分隔输出。最少 `JobIDRaw,Submit,Start`。可追加 `Eligible,WorkersReady,FirstBatch,FirstUpdate,End,State`，时间使用同一时基的 ISO 8601。`--devices` 指该阶段独占的固定卡数。

## 怎么分析

1. 先以作业尝试为单位对齐时间，区分 .batch 子步骤和父作业。多次重试同名时先分开。
2. 缺中间里程碑时将相邻已知时间合为一个区段，不猜测镜像或数据读取各占多少。
3. 没有首次更新且已结束时只报告占用时长。对成功、取消和失败作业分别统计。

## 交付与限制

报告最长已知区段、是否到达首次更新和卡时。卡时按分配后至首次更新或结束计，未证明这些设备一直空闲。单份 sacct 不足以判断训练侧第一步。

核查启动器配置用 `training-launch-audit`，训练后续慢再用 `training-input-stalls`。

参考 [sacct 字段定义](https://slurm.schedmd.com/sacct.html)
