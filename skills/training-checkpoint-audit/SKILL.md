---
name: training-checkpoint-audit
description: 在加载大模型前核对 Hugging Face safetensors 索引、缺失分片、张量归属、形状和字节边界。适合权重搬运、导出、转换或读取报错后。
---

# 权重分片与索引核对

从 `model.safetensors.index.json` 开始。工具读取索引、各文件的头部及文件大小，不读张量值，不调用模型代码。演示刻意缺少一个分片。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-checkpoint-audit
python3 "$S/scripts/shards.py" "$S/examples/model.safetensors.index.json"
```

把路径换成真实索引。分片必须在索引所在目录树内。符号链接解析到目录之外时不跟随，先核实资产来源。

## 怎么分析

1. 检查 `weight_map` 的键和相对路径，一个张量只能有一个归属。
2. 核对各分片头部的张量名、形状、dtype 和相对数据区的偏移，寻找重叠、空洞或截断。
3. 给出涉及的文件、张量和结构问题。未知 dtype 保留为未验证。

## 交付与限制

结构一致不能排除内容损坏，也不验证 Python pickle、分布式优化器分片或训练进度。请勿将真实权重加入仓库。

加载后参数精度与下一步更新由 `training-resume-check` 核实。

参考 [safetensors 文件格式](https://github.com/safetensors/safetensors#format) · [Transformers 分片权重](https://huggingface.co/docs/transformers/main/big_models)
