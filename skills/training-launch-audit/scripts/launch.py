"""Slurm 与 torchrun 启动核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import shlex


def value(tokens, *keys):
    found = None
    for i, token in enumerate(tokens):
        for key in keys:
            if token == key:
                found = tokens[i + 1] if i + 1 < len(tokens) else "?"
            elif token.startswith(key + "="):
                found = token[len(key) + 1:]
            elif len(key) == 2 and token.startswith(key) and len(token) > 2:
                found = token[2:]
    return found


def number(raw, key, notes):
    if raw is None:
        return None
    if raw.isdecimal() and int(raw) > 0:
        return int(raw)
    notes.append(f"{key} 不是明确正整数，请核实展开值")
    return None


def launcher_options(tokens):
    # A training script may itself have options with the same spelling as torchrun.
    flags = {"--standalone", "--no-python", "--no_python", "--run-path", "--run_path",
             "--module", "-m", "--role-is-worker", "--use-env", "--use_env"}
    i = 0
    while i < len(tokens) and tokens[i].startswith("-") and tokens[i] != "--":
        flag = tokens[i]
        i += 1
        if "=" not in flag and flag not in flags:
            if i == len(tokens) or tokens[i].startswith("-"):
                break
            i += 1
    return tokens[:i]


def analyze(args):
    directives, commands, issues, notes = [], [], [], []
    seen = False
    script = args.script.read_text(encoding="utf-8").replace("\\\n", " ")
    for i, line in enumerate(script.splitlines(), 1):
        line = line.strip()
        if line == "#SBATCH" or line.startswith(("#SBATCH ", "#SBATCH\t")):
            if seen:
                issues.append(f"第 {i} 个逻辑行的 #SBATCH 位于命令之后，不生效")
            else:
                directives += shlex.split(line[7:], comments=True)
        elif line and not line.startswith("#"):
            seen = True
            parts = shlex.split(line, comments=True)
            if not parts:
                continue
            if Path(parts[0]).name in ("srun", "torchrun"):
                commands.append(parts)
    nodes = number(value(directives, "--nodes", "-N"), "nodes", notes)
    per_node = number(value(directives, "--ntasks-per-node"), "ntasks-per-node", notes)
    total = number(value(directives, "--ntasks", "-n"), "ntasks", notes)
    devices = number(value(directives, "--gpus-per-node"), "gpus-per-node", notes)
    if args.devices_per_node is not None:
        if args.devices_per_node < 1:
            raise ValueError("每节点设备数必须为正")
        if devices and devices != args.devices_per_node:
            issues.append("脚本请求的设备数与提供的每节点设备数不同")
        devices = args.devices_per_node
    workers, launchers = None, None
    if len(commands) != 1 or not any(Path(t).name == "torchrun" for t in commands[0]):
        notes.append("需要唯一一条直接启动的 torchrun 命令，手工核实包装器、分支或多个作业步")
    else:
        cmd = commands[0]
        idx = next(i for i, t in enumerate(cmd) if Path(t).name == "torchrun")
        run = launcher_options(cmd[idx + 1:])
        if any(t in ("&&", "||", "|", ";") or t.endswith((";", "&&", "||")) for t in cmd):
            notes.append("复合命令请手工核实")
        elif idx > 1:
            notes.append("srun 存在额外参数，需要核实调度器实际任务数")
        elif idx == 1:
            if nodes and per_node and total and total != nodes * per_node:
                notes.append("总任务与每节点上限不同，需核对实际任务放置")
            launchers = total or (nodes * per_node if nodes and per_node else None)
        else:
            launchers = 1
        requested = number(value(run, "--nnodes"), "nnodes", notes)
        workers = number(value(run, "--nproc-per-node", "--nproc_per_node"), "nproc-per-node", notes)
        if nodes and requested and nodes != requested:
            issues.append("torchrun 的 nnodes 与申请节点数不同")
        if nodes and launchers and launchers != nodes:
            issues.append(f"按当前配置将有 {launchers} 个启动器，约定每节点一个，共需 {nodes} 个")
        if nodes and nodes > 1 and "--standalone" in run:
            issues.append("多节点作业使用了单机 standalone 模式")
        if nodes and nodes > 1 and not value(run, "--rdzv-endpoint", "--rdzv_endpoint", "--master-addr", "--master_addr"):
            notes.append("核对多节点会合地址、节点标识与实际可达性")
        if not requested:
            notes.append("请核对实际 nnodes")
    world = launchers * workers if launchers and workers else None
    capacity = nodes * devices if nodes and devices else None
    if world and capacity and world > capacity:
        issues.append(f"预计拉起 {world} 个进程，超过 {capacity} 张卡")
    if world and capacity and world < capacity:
        notes.append(f"预计只有 {world} 个进程，核对 {capacity} 张卡是否都需使用")
    if not world or not capacity:
        notes.append("无法从字面量确认进程数和设备容量")
    return dict(summary=f"静态估计进程数 {world or '未知'}，设备数 {capacity or '未知'}，发现 {len(issues)} 处冲突。",
                details=issues + notes, issues=issues, unverified=notes, estimated_workers=world, devices=capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("script", type=Path)
    parser.add_argument("--devices-per-node", type=int)
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-launch-audit/v1"
        if args.json:
            print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        else:
            print(result["summary"])
            for note in result.get("details", []):
                print(f"- {note}")
    except (ValueError, OSError, OverflowError, RecursionError) as exc:
        print(f"输入无法使用　{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
