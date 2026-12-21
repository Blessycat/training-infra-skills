---
name: safetensors-checkpoint-audit
description: 检查 Hugging Face Safetensors 权重目录、索引、分片或单文件中的缺失、截断、重叠和张量尺寸异常。用于模型加载失败或权重转存后的结构验收。
---

# Safetensors 权重检查

直接读取模型目录或文件。`S` 为本 Skill 目录。

```text
python3 "$S/scripts/shards.py" <模型目录或文件> [--blob-dir <可信缓存目录>] [--json]
```

- [检查器](scripts/shards.py)优先解析唯一的 `*.safetensors.index.json`，按 `weight_map` 分组核对张量所属文件、缺片、重复键和总字节数。存在多个索引时传入目标索引本身。
- 未提供索引时，支持单文件和同前缀的编号分片。核对编号完整性、同名张量、dtype、形状、偏移、文件长度。无法还原预期的完整参数集合时写入 `unverified`。
- 默认不跟随指向目录外的分片。对于已有的可信 Hugging Face 缓存，明确传入对应仓库的 `blobs` 目录。拒绝索引中的绝对路径和父级跳转。
- 按文件和张量返回 `issues`，区分损坏、缺失及尚未识别的数据类型。先复核传输完整性，再考虑重新导出对应分片。不要直接改写索引、权重或缓存。
- 只读文件头和长度，无法证明权重值、模型语义、优化器状态或断点恢复正确。需要逐值核验时使用续训检查或上游转换工具。
