"""Slurm 与 torchrun 启动核对。Offline analysis, Python 3.9+."""
import argparse
import json
from pathlib import Path
import sys
import shlex
import re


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


def command(parts, variables, notes):
    """Expand only standalone literal assignments, without shell execution."""
    if not parts:
        return []
    if parts[0] == "export":
        parts = parts[1:]
    if len(parts) == 1 and re.fullmatch(r"[A-Za-z_]\w*=.*", parts[0]):
        key, val = parts[0].split("=", 1)
        default = re.fullmatch(r"\$\{([A-Za-z_]\w*):?-([\w./-]+)\}", val)
        if default and default[1] == key:
            variables.setdefault(key, default[2])
            if key in {"NGPU", "NNODES", "NPROC_PER_NODE", "MODULE", "CONFIG", "ENTRYPOINT"}:
                notes.append(f"{key} 使用脚本中的环境默认值，需核实启动时覆盖")
        elif re.fullmatch(r"[\w./-]+", val):
            variables[key] = val
        else:
            variables.pop(key, None)
        return []
    while parts and re.fullmatch(r"[A-Za-z_]\w*=.*", parts[0]):
        parts = parts[1:]
    clean = []
    for part in parts:
        prefix, sep, token = part.rpartition("=")
        if token.startswith("$"):
            token = variables.get(token[1:].strip("{}"), token)
        clean.append(prefix + sep + token)
    if clean and Path(clean[0]).name == "exec":
        clean = clean[1:]
    for i, token in enumerate(clean):
        if (re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", Path(token).name)
                and clean[i+1:i+3] == ["-m", "torch.distributed.run"]):
            return clean[:i] + ["torchrun"] + clean[i+3:]
    return clean


def torchrun_index(parts):
    if not parts:
        return None
    if Path(parts[0]).name == "torchrun":
        return 0
    if Path(parts[0]).name == "srun":
        return next((i for i, t in enumerate(parts) if Path(t).name == "torchrun"), None)
    return None


def python_entry(parts):
    """Recognize a literal Python entry, not its worker count or dynamic command substitutions."""
    if not parts:
        return None
    offset = 1 if Path(parts[0]).name in ("exec", "srun") else 0
    if offset == len(parts) or not re.fullmatch(r"python(?:\d+(?:\.\d+)?)?", Path(parts[offset]).name):
        return None
    rest = parts[offset+1:]
    while rest and rest[0] in ("-B", "-u", "-O", "-OO", "-I", "-E", "-s"):
        rest = rest[1:]
    if not rest or any(t in ("&&", "||", "|", ";") or t.endswith((";", "&&", "||")) for t in rest):
        return None
    if rest[0] == "-m" and len(rest) > 1 and re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", rest[1]):
        return rest[1:]
    if not rest[0].startswith("-") and rest[0].endswith(".py") and "$" not in rest[0]:
        return rest
    return None


def analyze(args):
    directives, commands, issues, notes = [], [], [], []
    variables = {}
    python_calls = []
    seen = False
    raw = args.script.read_text(encoding="utf-8")
    # A continued shell command is selected at its first physical line.
    starts = [1] + [n + 1 for n, text in enumerate(raw.splitlines(), 1) if not text.endswith("\\")]
    script = raw.replace("\\\n", " ")
    selected = getattr(args, "launcher_line", None)
    candidates = []
    for i, line in enumerate(script.splitlines(), 1):
        line = line.strip()
        if line == "#SBATCH" or line.startswith(("#SBATCH ", "#SBATCH\t")):
            if seen:
                issues.append(f"第 {i} 个逻辑行的 #SBATCH 位于命令之后，不生效")
            else:
                directives += shlex.split(line[7:], comments=True)
        elif line and not line.startswith("#"):
            seen = True
            try:
                parts = command(shlex.split(line, comments=True), variables, notes)
            except ValueError:
                notes.append(f"第 {i} 个逻辑行无法静态解析")
                continue
            if not parts:
                continue
            candidate = python_entry(parts)
            if not candidate and torchrun_index(parts) is None:
                continue
            number_in_file = starts[i - 1]
            candidates.append(dict(line=number_in_file, kind="python" if candidate else "torchrun"))
            if selected is not None and number_in_file != selected:
                continue
            if candidate:
                python_calls.append(candidate)
            else:
                commands.append(parts)
    if selected is not None and not (commands or python_calls):
        raise ValueError("--launcher-line 需要指向可识别启动命令的首个物理行")
    if selected is not None:
        notes.append(f"仅核对第 {selected} 行开始的命令，实际分支、环境覆盖和前置步骤需结合运行记录确认")
    elif len(candidates) > 1:
        locations = ", ".join(f"{c['line']} ({c['kind']})" for c in candidates[:12])
        notes.append(f"多个启动命令，需用 --launcher-line 选择首行。候选 {locations}")
    if any(t in script for t in ("if [", "if test ", "case ")) and candidates:
        notes.append("启动脚本含条件分支，静态分析不能确定实际执行路径")
    nodes = number(value(directives, "--nodes", "-N"), "nodes", notes)
    per_node = number(value(directives, "--ntasks-per-node"), "ntasks-per-node", notes)
    total = number(value(directives, "--ntasks", "-n"), "ntasks", notes)
    devices = number(value(directives, "--gpus-per-node"), "gpus-per-node", notes)
    gres = value(directives, "--gres")
    if devices is None and gres:
        found = re.fullmatch(r"gpu(?::[\w.-]+)?:(\d+)", gres)
        if found:
            devices = number(found[1], "gres", notes)
    if args.devices_per_node is not None:
        if args.devices_per_node < 1:
            raise ValueError("每节点设备数必须为正")
        if devices and devices != args.devices_per_node:
            issues.append("脚本请求的设备数与提供的每节点设备数不同")
        devices = args.devices_per_node
    workers, launchers, requested, application = None, None, None, []
    if not commands and len(python_calls) == 1:
        application = python_calls[0]
        notes.append("只确认 Python 入口，进程数需从实际调度、进程创建逻辑或日志核实")
    elif len(commands) != 1 or python_calls:
        notes.append("没有唯一可确认的训练启动命令，需核实包装器、条件分支及多个作业步")
    else:
        cmd = commands[0]
        idx = torchrun_index(cmd)
        run = launcher_options(cmd[idx + 1:])
        application = cmd[idx + 1 + len(run):]
        if any(t in ("&&", "||", "|", ";") or t.endswith((";", "&&", "||")) for t in cmd):
            notes.append("复合命令请手工核实")
            application = []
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
        if "--standalone" in run and not requested and not value(run, "--nnodes"):
            requested = 1
        if requested and not nodes and idx == 0 and requested > 1 and launchers:
            launchers = requested
            notes.append("按 torchrun 目标节点数估算全局进程，需核实各节点均已启动")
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
    count = nodes or requested
    capacity = count * devices if count and devices else None
    if world and capacity and world > capacity:
        issues.append(f"预计拉起 {world} 个进程，超过 {capacity} 张卡")
    if world and capacity and world < capacity:
        notes.append(f"预计只有 {world} 个进程，核对 {capacity} 张卡是否都需使用")
    if not world or not capacity:
        notes.append("无法从字面量确认进程数和设备容量")
    if hasattr(args, "application"):
        args.application[:] = application
    entry = application[0] if application and re.fullmatch(r"[\w./-]+", application[0]) else None
    return dict(nodes=nodes, nnodes=requested, nproc_per_node=workers, entry=entry,
                candidates=candidates, selected_line=selected or (candidates[0]["line"] if len(candidates) == 1 else None),
                summary=f"静态估计进程数 {world or '未知'}，设备数 {capacity or '未知'}，发现 {len(issues)} 处冲突。",
                details=issues + notes, issues=issues, unverified=notes, estimated_workers=world, devices=capacity)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("script", type=Path)
    parser.add_argument("--devices-per-node", type=int)
    parser.add_argument("--launcher-line", type=int, help="选择启动命令在原脚本中的首行，行号从 1 开始")
    parser.add_argument("--json", action="store_true", help="输出结构化结果")
    args = parser.parse_args()
    try:
        result = analyze(args)
        result["schema"] = "training-preflight/launch/v1"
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
