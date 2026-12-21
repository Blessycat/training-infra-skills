# 两次同样的步时下降

只需 Python 3.9+ 标准库。例子全部合成，刻意在日志中加入实际训练可能没有的工作量和阶段字段。

```bash
S=skills/training-run-compare
E="$S/examples"
python3 "$S/scripts/compare.py" "$E/base.txt" "$E/candidate.txt" --facts "$E/facts.json"
python3 "$S/scripts/compare.py" "$E/base.txt" "$E/controlled.txt" --facts "$E/controlled.json"
python3 -B -m unittest discover -s "$S/tests" -v
```

| 验收点 | 第一次 | 固定工作量后 |
| --- | --- | --- |
| 预热 | 均排除第 1 步 | 均排除第 1 步 |
| 稳态步时 | 10 s → 8 s | 10 s → 8 s |
| 吞吐 | 1,000 → 900，有效 token/s 下降 10% | 1,000 → 1,250，提高 25% |
| 归因 | 工作量改变，无法归因给优化 | 示例提供了受控条件，达到 5% 目标 |
| 数值 | 第 3 步 loss 超出容差，先查样本 | 两个记录点均在约定容差内 |

给第一条命令加 `--html` 并将标准输出保存到新文件，可以查看独立的曲线报告。长序列图上按区间保留首尾点和极值，缺步时断开。统计和 `--json` 保留全部共同点，复核行号请优先看原始日志。报告不嵌入原日志，仍要按实验结果的公开范围分享。

再去掉 `--facts`，即使案例仍有吞吐数字，也不能声明目标通过。删掉一个梯度值，应保留其他指标并撤销该项通过。重启后重复同一步，未指定区段应先要求区分。
