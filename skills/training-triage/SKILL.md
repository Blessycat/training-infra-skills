---
name: training-triage
description: 用户只有训练症状或材料，尚未确定用哪项 Skill 时，按问题和输入格式选择第一步。可查询本仓目录并核对已存在的 msagent 元数据。
---

# 按现象和材料选择工具

先问训练卡在哪一段、现有材料能说明什么。明确是某项分析时直接用相应工具。这里仅提供候选和缺少的输入，不能代替实际分析。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-triage
python3 "$S/scripts/route.py" "训练突然超时，我只有各 Rank 日志，应该先查什么？"
```

用 `--catalog native` 列本仓入口，`--catalog msagent` 看可选上游。`--kind` 限定材料格式。`--artifact 文件` 只读普通文件头部至多 64 KiB，按结构猜格式，压缩文件和未知格式请明确说明。

## 怎么分析

1. 分清用户要找的是第一次异常、设备瓶颈还是两轮收益。可以从 [常见问题](examples/scenarios.json) 查最接近的起点。
2. 先按材料类型筛选，再按名称、最长匹配短语和命中数量排序。并列时列出候选，提示补什么。用推荐入口前复核实际输入、时钟、并行角色和窗口。
3. 读对应 Skill 的 SKILL.md。输出本次能确认的事实和证据位置。后续建议只有在已有结果支持时才采用，不自动沿着 next 循环。

## 交付与限制

明确给出推荐的工具、材料、已知限制和下一项核验。默认只匹配本仓。主动声明上游类型或完整名称后才能推荐 msagent 专项。脚本不安装、不执行推荐项、不发起网络请求。

`--msagent-root` 接受 msagent 项目根、skills 根或已安装的目录。`metadata_found` 只证明找到了同名清单，不验证其版本、脚本或运行环境。遇到真机执行、训练、写入和敏感数据时，按当前授权范围处理。

[输入约定与反例](references/guide.md)　参考 [msagent 目录与示例](https://github.com/Ascend/msagent/blob/9ffb1c767b3147cd6e4c5525143ee602dd0438e4/skills/README.md)
