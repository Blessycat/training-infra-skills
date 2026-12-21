---
name: training-packing-check
description: 逐 token 检查序列打包后的标签错移、文档串接、填充监督和位置重置。适用于 SFT 模板切换、预训练 packing、长上下文改造。
---

# 打包样本与标签检查

先确认标签约定。数据加载器已经做了 next-token 移位就选 shifted，模型内部做移位则选 unshifted。两者不能混用。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-packing-check
python3 "$S/scripts/packing.py" "$S/examples/packs.jsonl" --labels shifted --reset-positions
```

每行一组 `input_ids`、`labels`、`cu_seqlens`。累计边界从零开始，末项为不含右侧 padding 的有效长度。可加 `position_ids`。需在完整序列上抽检，先合并 CP 片段。

## 怎么分析

1. 按每个文档独立预测的约定核对边界。shifted 的末位置应忽略，unshifted 的新文档首标签应忽略。
2. 只比较未掩码的有效标签，不要求所有提示词参与监督。需要从零重排位置时加 `--reset-positions`。
3. 查看原行号与位置，复核真实注意力实现是否隔离了文档。此脚本不验证注意力内核。

## 交付与限制

报告位置、异常类别和监督数量，不展示原 token。仅适用于右填充、文档相互隔离、普通因果目标。跨文档连续训练、多模态特殊标签或自定义位置编码需另行确认。

在改造前后用 `training-sample-audit` 确认每次更新的样本及次数。

参考 [序列打包对照](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/a89b593f49059f0ec0213fdaeac072c6b545c12d/skills/nemo-mbridge-perf-sequence-packing/SKILL.md)
