---
name: training-launch-audit
description: 只读解析 sbatch 脚本，核对资源请求、srun 任务数、torchrun 节点数与每节点进程数。定位重复拉起、多节点只起一份和被忽略的资源声明。
---

# Slurm 与 torchrun 启动核对

提交作业前先数清节点、每节点启动器和每启动器拉起的工作进程。脚本作为文本读取，绝不执行。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-launch-audit
python3 "$S/scripts/launch.py" "$S/examples/launch.sbatch" --devices-per-node 8
```

仅针对一作业一步、每节点一个 torchrun 启动器且每个进程使用一张卡的配方。可以显式填写 `--devices-per-node`，它应来自真实分配结果。

## 怎么分析

1. 定位脚本中第一条实际命令，之后才出现的资源声明不生效。
2. 对齐节点数、每节点任务数、显卡分配和 nproc-per-node。命令行 srun 覆盖项、包装器和动态值需另核。
3. 多机核对 rendezvous、主地址和各节点身份。把确认后的全局进程数交给 `training-preflight`。

## 交付与限制

只分析字面数字和单条直接启动的 torchrun。不会求值变量、执行 shell 或接触集群。输出为静态估计，不能证明已调度成功。

实际启动慢时用 `training-startup-timeline`，进程已退出则用 `training-failure-triage`。

参考 [Slurm sbatch](https://slurm.schedmd.com/sbatch.html) · [torchrun](https://docs.pytorch.org/docs/stable/elastic/run.html)
