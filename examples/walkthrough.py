"""Offline example only. Run three public CLIs against a single synthetic case."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

SKILLS = Path(__file__).resolve().parents[1] / "skills"
PREFLIGHT = SKILLS / "training-preflight"
COMPARE = SKILLS / "training-run-compare"
PROFILE = SKILLS / "fsdp2-profiling-analysis"
# Only the example data builder is shared. Installed skills have no cross-imports.
sys.path.insert(0, str(PREFLIGHT / "examples"))
from demo import fake_evidence


def invoke(script, *args):
    proc = subprocess.run([sys.executable, "-B", str(script), *map(str, args)],
                          text=True, capture_output=True)
    if proc.returncode:
        raise SystemExit(f"{script.name} ({proc.returncode})\n{proc.stderr or proc.stdout}")
    return proc.stdout


def write_updates(folder, label, wall_ms):
    # Simulated job-wide wall time, independently recorded from the rank-0 profiler.
    log = folder / f"{label}.jsonl"
    with log.open("w", encoding="utf-8") as out:
        for update, ms in enumerate(wall_ms, 70):
            row = {"step": update, "rank": 0, "attempt": 0, "phase": "steady",
                   "effective_tokens": 10000, "seconds": ms / 1000,
                   "loss": 1.5, "grad_norm": 0.32, "memory_gib": 32}
            print(json.dumps(row), file=out)
    return log


def walkthrough(folder, with_map):
    print("合成案例　改动后吞吐上升，能归功于通信优化吗？")
    evidence = folder / "short.json"
    evidence.write_text(json.dumps(fake_evidence()), encoding="utf-8")
    ready = json.loads(invoke(PREFLIGHT / "scripts/preflight.py",
                              PREFLIGHT / "examples/slots.json", "--world-size", 8,
                              "--evidence", evidence, "--json"))
    print(f"1. 训前检查　{ready['world_size']} 卡，独立 DP {ready['mesh']['dp']}，"
          f"每次更新 {ready['batch']['global_slots']} 个槽位。短训清单通过。")
    a = write_updates(folder, "A", [120, 120, 120])
    b = write_updates(folder, "B", [110, 110, 110])
    result = json.loads(invoke(COMPARE / "scripts/compare.py", a, b, "--facts",
                               COMPARE / "examples/controlled.json", "--json"))
    if result["comparability"]["state"] != "comparable":
        raise SystemExit("当前两轮条件不支持归因，停止演示")
    print(f"2. 两轮对比　每次实际训练 10,000 个有效 token，"
          f"全局吞吐变化 {result['observed_throughput_change_pct']:+.2f}%。")
    # This correspondence is known only because we constructed the data.
    # Do not infer it from the magnitude or proximity of the two step counters.
    mapping = {70: 7, 71: 8, 72: 9} if with_map else {}
    updates = result["window"]["common"]
    if any(update not in mapping for update in updates):
        print("3. 没有更新与采集窗口的对应记录。保留吞吐结果，停止通信归因。")
        return
    steps = [mapping[i] for i in updates]
    print(f"3. 根据示例中的同步标记，更新 {updates} 对应 profiler Step {steps}。")
    profile = folder / "profile"
    invoke(PROFILE / "examples/make_demo.py", profile)
    paired = json.loads(invoke(PROFILE / "scripts/step_summary.py", profile / "A",
                               "--rank", 0, "--steps", *steps, "--candidate", profile / "B"))
    delta = paired["paired_median_delta"]
    print(f"4. Rank 0 配对差的中位数　Stage {delta['duration_s'] * 1000:+.2f} ms，"
          f"Free {delta['free'] * 1000:+.2f} ms，"
          f"未被计算覆盖的通信 {delta['uncovered_communication'] * 1000:+.2f} ms。")
    print("这些记录没有显示 Rank 0 的未覆盖通信减少。还要核对其他进程和采集窗外的耗时。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-map", action="store_true", help="remove the update-to-profiler evidence")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="training-infra-example-") as folder:
        walkthrough(Path(folder), not args.without_map)


if __name__ == "__main__":
    main()
