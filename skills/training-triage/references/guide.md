# 先用材料排除不合适的工具

```bash
S=skills/training-triage
python3 "$S/scripts/route.py" --catalog native --domain performance
python3 "$S/scripts/route.py" "训练全都超时" --kind rank-logs
python3 "$S/scripts/route.py" "训练全都超时" --kind flight-recorder
python3 "$S/scripts/route.py" "哪个 Rank 先出现 NaN" --kind msprobe-dump
python3 "$S/scripts/route.py" --catalog msagent --msagent-root .msagent/skills
```

最后一条仅在已有该目录时使用。识别三种布局，分别为项目下的 `skills/领域/名称/SKILL.md`、目录下的 `领域/名称/SKILL.md` 和 `名称/SKILL.md`。仅查看文件开头的名称。清单与来源见 [routes.json](routes.json)。

- 只有超时日志时先看进程内的异常顺序。缺失转储会限制能否检查集体调用。
- 一份 PyTorch Trace 同时适合取数、内核和 FSDP。只给 `--kind trace` 时请说明要查哪一种。
- 只有 `trend.db` 但未提出梯度尖刺问题时，不自动委派尖刺分析。
- `--kind` 表示文件类型，不代表文件完整。仅凭目录名、文件名或短语不能证明故障原因。
- 单独安装此入口时，目录仍会列出全部本仓能力。`bundled` 表示代码随仓库提供，不表示已安装到当前 Agent。
