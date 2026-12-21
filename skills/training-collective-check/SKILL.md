---
name: training-collective-check
description: 比较 PyTorch Flight Recorder 的多 Rank JSON 导出，按进程组与 collective_seq_id 定位操作顺序和 AllReduce 输入形状差异。适用于通信超时、疑似调用错位。
---

# 集合通信序列核对

手里已经有同次作业的 Flight Recorder JSON。普通错误日志先做故障排查，HCCL DB 则优先走昇腾通信工具。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-collective-check
python3 "$S/scripts/collectives.py" --group 0 0="$S/examples/r0.json" 1="$S/examples/r1.json"
```

传入进程组 ID 和 `全局Rank=单进程JSON`。需要 `pg_config` 与 `entries`，成员来自 `ranks` 数组或 JSON 数组字符串。不要直接加载 pickle。

## 怎么分析

1. 检查组名、描述和有序成员。不同尝试或局部组标识未映射时先停下。
2. 按序号比较每个成员的相同调用。只对普通 all_reduce 的已知输入形状做附加核对，不要求 AllToAllV 等长。
3. 把缺日志、环形缓冲区已覆盖和可证实的操作不符分开。结合源代码调用栈和首个异常再定位。

## 交付与限制

重复序号、合并调用和点对点互发不在自动判断范围。只在同一组全员都有唯一条目时给出不符，不能从超时记录认定物理网络故障。

复杂合并、跨组重建和调用栈分析交给 NVRx 的 fr-analysis。

参考 [PyTorch 记录字段](https://github.com/pytorch/pytorch/blob/b42b51a1b38ef2e68d0a444e69f1476b9339e108/torch/distributed/flight_recorder/components/types.py) · [NVRx fr-analysis](https://github.com/NVIDIA/nvidia-resiliency-ext/blob/61803bca472b8554424a475fac44bb5623981304/src/nvidia_resiliency_ext/skills/nvrx-attr/fr-analysis/SKILL.md)
