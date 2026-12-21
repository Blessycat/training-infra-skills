"""Cross-check an interrupted two-rank run using only synthetic public CLI inputs."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

SKILLS = Path(__file__).resolve().parents[1] / "skills"


def run(name, script, *args):
    path = SKILLS / name / "scripts" / script
    p = subprocess.run([sys.executable, "-B", str(path), *map(str, args), "--json"],
                       capture_output=True, text=True, check=False)
    if p.returncode:
        raise ValueError(p.stderr.strip())
    data = json.loads(p.stdout)
    if data.get("schema") != name + "/v1":
        raise ValueError(f"unexpected output from {name}")
    return data


def record(folder, name, state):
    path = folder / name
    path.write_text(json.dumps(state), encoding="utf-8")
    return path


def walk(folder, missing_rank, fixed):
    logs = SKILLS / "training-failure-triage/examples"
    print("一次合成演练　两个 Rank，更新 15 已保存，更新 16 期间作业退出。")
    parts = ["0=" + str(logs / "rank0.txt")]
    if not missing_rank:
        parts.append("1=" + str(logs / "rank1.txt"))
    failure = run("training-failure-triage", "triage.py", *parts, "--world-size", 2, "--clocks-aligned")
    print("\n中断现场　" + failure["summary"])
    for note in failure["details"]:
        print("  " + note)
    if failure["first_observed"] is None:
        print("  缺少完整时间线，无法确定全局先后。下一次更新仍可独立核验。")

    reference = dict(boundary=15, next_update=16, microstep=0, world_size=2, lr=0.0001,
                     mode="resume", loaded=False, sample_digest="input16",
                     optimizer_dtype="bf16", optimizer_digest="state15", rng_digest="rng15",
                     weights_before="params15", weights_after="params16")
    restored = dict(reference, loaded=True)
    if not fixed:
        restored.update(optimizer_dtype="fp32", weights_after="different16")
    check = run("training-resume-check", "resume.py", record(folder, "reference.json", reference),
                record(folder, "restored.json", restored))
    print("\n恢复后　" + check["summary"])
    for note in check["details"]:
        print("  " + note)
    if check["update"] == "match":
        print("  第 16 次更新的记录与对照一致。只覆盖这一次更新。")
    elif "optimizer_dtype" in check["differences"]:
        print("  优化器状态精度与连续训练不同，需核对保存和加载时的类型转换。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--missing-rank", action="store_true", help="移除 Rank 1 日志")
    parser.add_argument("--fixed", action="store_true", help="模拟恢复后保留原优化器状态精度")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            walk(Path(tmp), args.missing_rank, args.fixed)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
