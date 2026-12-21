# fsdp-skills

**AllGather 跑了 13 ms，这一层就等了 13 ms 吗？**

训练开了 FSDP2 预取，性能图上还是一长排 AllGather。下一步该把预取再往前挪一层，还是先查别的通信？

这个仓库里的 [fsdp2-profile-analysis](skills/fsdp2-profile-analysis) 帮你读训练结束后留下的 profile。给它一次采集和你关心的 Step，它会把设备上的通信追到发起它的模块，列出当时还有哪些计算和通信在跑。你可以直接问它，也可以自己打开生成的 HTML 看时间线。

## 先看一次预取

拿仓库里的合成例子来说。`layers.1` 在第 10 ms 开始聚合参数，第 23 ms 结束。这 13 ms 可以拆开看。

| 这段时间发生了什么 | 一共多久 |
| --- | ---: |
| 设备还在做计算 | 8 ms |
| 没有计算，但专家通信也在跑 | 2 ms |
| 只剩这次 AllGather | 3 ms |

所以，值得点开细看的有那 **3 ms**。接下来还得问一句，假如参数已经到齐，计算那时能开始吗？这要看计算的其他依赖。单看 AllGather 的结束时间，算不出把预取提前能省多少。

在仓库根目录运行下面这条命令，打开打印出来的 `report.html`。只需要 Python 3.9 或更高版本，电脑上不用装 PyTorch，也不用连训练设备。

```bash
python3 skills/fsdp2-profile-analysis/examples/make_demo.py --report
```

## 换成自己的采集

用 Codex 时，把整个 [fsdp2-profile-analysis 目录](skills/fsdp2-profile-analysis) 放进 `~/.codex/skills/`。重新加载后，给它采集目录，再说清楚你想查什么。

> 用 $fsdp2-profile-analysis 看一下 ./profile 里 Rank 0 的 Step 7。哪个模块的 AllGather 最值得查？它是预取发起的吗？参数聚合完，过了多久才开始拷出？

手里有昇腾 PyTorch Profiler 导出的 `ascend_pytorch_profiler_*.db`，就从它开始。逐层分析还需要采集里保留了 FSDP 标记和通信连接。只有 `step_trace_time.csv` 时，可以比较几张卡或两轮训练。只有 PyTorch Chrome Trace 时，可以查框架有没有发起预取，无法仅凭这些标记判断设备等了多久。

如果你在用 TorchTitan，保留那次运行的并行配置和训练日志也很有用。它们能帮你核对分片组、重计算和保存检查点的时间。脚本离线运行，分享报告前请检查模块名和通信组名。

[不用 Agent，直接跑命令](skills/fsdp2-profile-analysis/references/commands.md) · [怎么认出是哪一层](skills/fsdp2-profile-analysis/references/attribution.md) · [TorchTitan 排查思路](skills/fsdp2-profile-analysis/references/diagnosis.md) · [仓库设计与测试](DESIGN.md)
