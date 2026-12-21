---
name: training-change-review
description: 读取统一 diff，按模型、数据、并行、内核和恢复风险生成补测清单，核对证据的版本与覆盖范围。用于训练 PR 评审。
---

# 训练改动与验证证据评审

拿到一个训练 PR，希望知道该补哪种验证。只读用户提供的统一 diff 和证据清单，不执行补丁、不合并代码。

## 直接试用

在仓库根目录运行。单独安装时，把 `S` 换成该 Skill 的目录。示例只使用合成数据。

```bash
S=skills/training-change-review
python3 "$S/scripts/review.py" "$S/examples/change.diff" --revision demo-v2 --claim-speed --evidence "$S/examples/evidence.json"
```

未提供证据时列出建议。提供清单时用 `--revision` 指定评审版本，每条记录给出 `check/status/source/revision`。`source` 是可回查的用例、日志行或报告位置，代码不访问它。

## 怎么分析

1. 定位 diff 的文件和改动行，逐项核实命中的风险。文档注释、重命名和动态分发都可能误判，需要人工复核。
2. 区分单测、实际调用、梯度与参数更新、续训和收益声明。`--claim-speed` 表示本次明确宣称提速。
3. 只把同版本且明确通过的证据记为已提供。失败优先于通过。需要对照实验时，检查样本、控制变量和开关实际调用记录。

## 交付与限制

输出启发式风险项及待补清单。通过标记是材料中的申报，评审人还要查证实际结果。未知文件不会自动放行，脚本不决定合入。

数据变动交给 `training-sample-audit`，保存路径用 `training-resume-check`，计算逻辑用 `training-numerics-diff`，吞吐声明用 `training-run-compare`。

参考 [TorchTitan-NPU 开发测试评审](https://github.com/cann-framework/torchtitan-npu/blob/d658d78ee900f62f73255f75e302ee9eedc50ac1/.agents/skills/developer-tests-review/SKILL.md) · [内核数值验证](https://github.com/pytorch/torchtitan/blob/78e711b483c3bdd2085d59c6f399cd03500f328e/.claude/skills/kernel-numerics-verifier/SKILL.md)
