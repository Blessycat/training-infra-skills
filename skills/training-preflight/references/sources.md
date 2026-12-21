# 依据与适用范围

Python 配方的静态检查对照 [TorchTitan 启动脚本](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/run_train.sh) 与[配置加载器](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/config/loader.py)。这一路径只解析源文件与明确的标量，不调用上游加载器。

这些链接固定到审阅版本。检查逻辑与样例独立编写，按实际训练分支重新核对字段含义。

- [TorchTitan 的并行网格](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/distributed/parallelism_context.py)、[更新预算](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/trainer.py)、[激活切分检查](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/torchtitan/training_engine.py)。槽位模式按 shard × CP × TP 能否被 EP 整除判断，序列切分开启时也考虑 TP。
- [TorchTitan v0.2.0 的并行维度](https://github.com/pytorch/torchtitan/blob/29624e37fa6dd319fd671b009338651b5c665da2/torchtitan/distributed/parallel_dims.py)、[梯度累积](https://github.com/pytorch/torchtitan/blob/29624e37fa6dd319fd671b009338651b5c665da2/torchtitan/train.py)与[配置字段](https://github.com/pytorch/torchtitan/blob/29624e37fa6dd319fd671b009338651b5c665da2/torchtitan/config/job_config.py)。样本模式另外区分 ETP 等于 1 或 TP，不能把新旧 EP 规则混用。
- [TorchTitan-NPU 的长训准备](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/algorithm-training-bringup/SKILL.md)启发了按实际展开值、分片监督和短训记录分别核验。本工具不启动作业。
- [Slurm 作业就绪检查](https://github.com/EnjiXiong/using-slurm-Ascend/blob/56719756a4c0d9039343f6882a1e9fa827ec74e4/skills/hpc4-domestic-readiness/SKILL.md)用于梳理资源与入口清单，不假设特定站点的账户、分区或路径。
