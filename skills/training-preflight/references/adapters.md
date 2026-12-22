# 解析范围

## 工程与入口

[源码导航](../scripts/source_review.py)从 Python 语法树提取函数、调用点、位置和部分清单文件名。优先看明确的训练入口。目录自动扫描最多遍历 4096 个文件名，最多分析 96 个 Python 文件、总计 6 MiB，单文件上限 1 MiB，保留 160 个候选位置。`partial` 表示截断或解析失败。`--entry` 限定源码扫描，命令行路径相对当前工作目录。扫描不到时直接追踪启动器、注册表或其他语言的实现。

同名函数可以有不同含义。先读调用对象和分支，再区分优化器、学习率调度器、梯度缩放器和计时器。静态位置不参与运行时成功判定。环境清单只能指示依赖的声明位置。

## 启动与配置

- [启动脚本核算](../scripts/launch.py)支持直接调用的 `torchrun`、`python -m torch.distributed.run` 和部分 Slurm 参数。单一的 `python <文件>` 或 `python -m <模块>` 命令也可用于定位入口和直接引用的配置。仅处理可确认的简单字面量。同时存在多个启动脚本时不按框架选择。可用 `--script` 指定。入口未定但已给出日志、源码入口、配置或调度记录时，保留独立检查结果，列出候选脚本。未绑定的候选配置按需要用 `--config` 选择。使用 `--devices-per-node`、`--world-size` 和 `--data-replicas` 时给出配额或实际分组的证据。
- 同一脚本包含多条启动命令时，`launch.candidates` 列出命令类型和原文件起始行。先结合实际分支、工作目录与日志确定目标，再用 `--launcher-line <行号>` 选择。行号从 1 开始，续行按第一行计。选择某行仅核对这条命令，还需确认实际配置覆盖和前置步骤。
- 其他启动器、容器和调度系统应逐层追踪 worker 创建、环境注入及最终命令。启动器不可识别时，可独立使用日志、明确生效的全局进程数及[固定样本批量核算](inputs.md)。不要把节点内编号当成全局 Rank。
- `--framework auto` 仅在训练入口指向 `torchtitan.train`、`torchtitan/train.py` 或已明确选择 Python 配方时进入 TorchTitan 检查。`generic` 禁用专项解析。封装入口确认实现后可用 `--framework torchtitan`。顶层 `training` 和 `parallelism` 无法证明框架身份。
- 通用路径识别部分 Megatron 命令行参数、DeepSpeed JSON 及 Trainer 批量字段。YAML 需 PyYAML 6+，拒绝别名。TOML 需 Python 3.11+。缺少配置解析依赖时回到工程原文核查。
- TorchTitan 的 Python 配方可用 `--recipe-module` 和 `--recipe-name` 明确指定。只读字面量和可确定的默认值。核对命令行覆盖、并行约束和运行时预算后再解释[专项配方输出](inputs.md)。基准任务主动关闭保存时，单列长训风险。参见[实现依据](sources.md)。

## 已有作业

`--attempt` 选择启动尝试。传入 `--accounting <sacct文件> --job <JobIDRaw>` 可用[时间线](../scripts/startup.py)读取带表头的 `sacct -P` 记录。仅有时钟同步依据时加 `--clocks-aligned`。区分首次打印和实际更新。

主入口加 `--json` 输出明细。退出 1 表示检测到冲突，2 表示输入错误，0 表示报告已生成。读 `status`、`blockers`、`warnings` 和 `world_sources` 确认覆盖范围。专项脚本的退出码见[验收说明](evaluation.md)。
