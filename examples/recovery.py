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


def record(folder, name, *rows):
    path = folder / name
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def walk(folder, missing_rank, fixed):
    logs = SKILLS / "training-failure-triage/examples"
    print("一次合成演练　两个 Rank，更新 15 已保存，更新 16 期间作业退出。")
    route = run("training-triage", "route.py", "所有进程都超时了吗？", "--artifact", logs / "rank0.txt")
    if route["recommended"] != "training-failure-triage":
        raise ValueError("先确认是否有按 Rank 拆开的日志")
    parts = ["0=" + str(logs / "rank0.txt")]
    if not missing_rank:
        parts.append("1=" + str(logs / "rank1.txt"))
    failure = run("training-failure-triage", "triage.py", *parts, "--world-size", 2, "--clocks-aligned")
    print("\n中断现场　" + failure["summary"])
    for note in failure["details"]:
        print("  " + note)
    if failure["first_observed"] is None:
        print("  缺少完整时间线，无法确定全局先后。下一次更新仍可独立核验。")

    # These IDs stand for independently recorded, ordered batches at the same boundary.
    planned = [["A", "B"], ["C", "D"]]
    actual = planned if fixed else [["A", "B"], ["C", "C"]]
    def state(batches, resumed):
        return dict(boundary=15, next_update=16, microstep=0, world_size=2, lr=0.0001,
                    mode="resume", loaded=resumed, sample_digest="".join(sum(batches, [])),
                    optimizer_dtype="fp32", optimizer_digest="state15", rng_digest="rng15",
                    weights_before="params15", weights_after="params16" if batches == planned else "other16")

    reference = record(folder, "reference.json", state(planned, False))
    restored = record(folder, "restored.json", state(actual, True))
    check = run("training-resume-check", "resume.py", reference, restored)
    print("\n恢复后　" + check["summary"])
    for note in check["details"]:
        print("  " + note)
    if "sample_digest" not in check["differences"]:
        if check["update"] == "match":
            print("  第 16 次更新的记录与对照一致。只覆盖这一次更新。")
        return

    def audit_file(name, batches):
        return record(folder, name, *[dict(dp=i, ids=ids, update=16, effective_tokens=200)
                                      for i, ids in enumerate(batches)])
    result = run("training-sample-audit", "samples.py", audit_file("ref.jsonl", planned),
                 audit_file("actual.jsonl", actual), "--dp-a", 2, "--dp-b", 2)
    print("\n样本核对　" + result["summary"])
    for row in result["updates"]:
        if row["status"] == "changed":
            print(f"  更新 {row['update']}，有效 token 差 {row['effective_delta']}。")
            for label, key in (("少读", "missing_examples"), ("多读", "extra_examples")):
                for sample, n in row[key]:
                    print(f"  {label} {sample} 共 {n} 次")
            print("  先查数据游标和采样器恢复。加载成功、监督总量相同，都不足以证明接着上次的样本训练。")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--missing-rank", action="store_true", help="移除 Rank 1 日志")
    parser.add_argument("--fixed", action="store_true", help="模拟恢复后读到正确的下一批数据")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        try:
            walk(Path(tmp), args.missing_rank, args.fixed)
        except (OSError, ValueError) as exc:
            parser.error(str(exc))


if __name__ == "__main__":
    main()
