"""Inspect a training project, sbatch file or recipe in place. Never import or run the target."""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
import re
import shlex
import sys

import launch
import native_logs as logs
import preflight
import project_config
import startup
import source_review


def choose(paths, option):
    if len(paths) > 1:
        raise ValueError(f"有多个候选，请用 {option} 指定本次作业。{[str(p) for p in paths[:12]]}")
    return paths[0] if paths else None


def script_candidate(path):
    """Apply the same entry rules to all candidates, independent of the framework."""
    if path.suffix not in {".sh", ".sbatch", ".slurm", ".bash"} or path.stat().st_size > 2**20:
        return False
    variables = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").replace("\\\n", " ").splitlines():
        try:
            parts = launch.command(shlex.split(raw, comments=True), variables, [])
        except ValueError:
            continue
        if launch.python_entry(parts) or launch.torchrun_index(parts) is not None:
            return True
    return False


def recipe_candidate(path):
    if path.suffix not in {".toml", ".json", ".yaml", ".yml"} or path.stat().st_size > 2**20:
        return False
    with path.open(encoding="utf-8", errors="replace") as source:
        header = source.read(2**20)
    return bool(re.search(r'\[parallelism\]|"parallelism"\s*:|"train_micro_batch_size_per_gpu"\s*:'
                          r'|"train_batch_size"\s*:|(?m:^\s*(parallelism|train_micro_batch_size_per_gpu|per_device_train_batch_size)\s*:)', header))


def referenced(root, script, application):
    flag = launch.value(application, "--job.config_file", "--job.config-file", "--config",
                        "--config-file", "--config_file", "--deepspeed_config", "--deepspeed")
    if flag and flag.endswith((".json", ".toml", ".yaml", ".yml")) and "$" not in flag:
        options = set()
        for base in (root, script.parent):
            candidate = (base / flag).resolve()
            if candidate.is_relative_to(root) and candidate.is_file():
                options.add(candidate)
        if not options:
            raise ValueError("启动命令引用的配置不存在或位于工程外，请明确指定 --config")
        return choose(sorted(options), "--config")
    return None


def simple_batch(application, doc, world, dp, issues, warnings):
    def count(key, flag):
        raw = launch.value(application, flag)
        raw = raw if raw is not None else doc.get(key)
        if raw in (None, "auto"):
            return None
        if not str(raw).isdecimal() or int(raw) < 1:
            warnings.append(f"{flag} 需要实际生效值")
            return None
        return int(raw)

    if "per_device_train_batch_size" in doc and "train_micro_batch_size_per_gpu" not in doc:
        doc = dict(doc, train_micro_batch_size_per_gpu=doc["per_device_train_batch_size"])
    local = count("train_micro_batch_size_per_gpu", "--micro-batch-size")
    total = count("train_batch_size", "--global-batch-size")
    acc = count("gradient_accumulation_steps", "--gradient-accumulation-steps")
    axes = [count(None, flag) for flag in ("--tensor-model-parallel-size", "--pipeline-model-parallel-size",
                                           "--context-parallel-size")]
    if all(axes):
        model = axes[0] * axes[1] * axes[2]
        if world % model:
            issues.append("TP × PP × CP 无法整除 world size")
        elif dp and dp != world // model:
            issues.append("独立数据副本数与并行轴冲突")
        else:
            dp = world // model
    if not any((local, total, acc, dp)):
        return None
    if dp and local and total and acc is None:
        if total % (local * dp):
            issues.append("全局批量无法按独立副本数和每卡微批整分")
        else:
            acc = total // (local * dp)
            warnings.append(f"按固定批量反推梯度累积为 {acc}，检查动态批量与调度配置")
    return preflight.fixed_batch(world, dp, local, acc, total)


def observe(path, attempt, mapping=None):
    ranks, worlds, streams = set(), set(), {}
    attempts, problems = set(), []
    metrics = 0
    for file in logs.log_files(path):
        if file.name.removesuffix(".gz") == "trainer_state.json":
            # Trainer history is not process liveness.
            continue
        for meta, line in logs.lines(file, mapping):
            if attempt is not None and meta["attempt"] != attempt:
                continue
            attempts.add(meta["attempt"])
            if meta["rank"] is not None:
                ranks.add(meta["rank"])
            # The process group often reports its size before the first update.
            sizes = [meta.get("projection", {}).get("world_size")]
            if line.startswith("{"):
                try:
                    event = json.loads(line)
                except ValueError:
                    event = None
                if isinstance(event, dict):
                    sizes.append(event.get("world_size"))
            else:
                found = re.search(r"\bworld[ _]size\s*[:=]\s*(\d+)(?![\w.])", line, re.I)
                if found:
                    sizes.append(found[1])
            for size in sizes:
                if size is not None:
                    n = logs.scalar(size)
                    if not logs.finite(n) or n < 1 or int(n) != n:
                        raise ValueError("日志中的 world size 需要正整数")
                    worlds.add(int(n))
            row = logs.metric_line(meta, line)
            if row and row.get("phase") in ("eval", "validation"):
                row = None
            if row and any(k in row for k in ("loss", "grad_norm", "step_s", "tps")):
                metrics += 1
                key = (file, row["rank"], row["local_rank"], row["attempt"])
                if key in streams and row["step"] < streams[key]["last_step"]:
                    raise ValueError(f"{file} 步号回退，请选择同一次启动的日志")
                current = streams.setdefault(key, dict(first=row, count=0))
                current["last_step"] = row["step"]
                current["count"] += 1
                for field in ("loss", "grad_norm"):
                    if field in row and not logs.finite(row[field]) and len(problems) < 10:
                        problems.append(f"{logs.where(row)} step {row['step']} 的 {field} 非有限")
            if re.search(r"OutOfMemoryError|CUDA out of memory|ChildFailedError|Traceback \(most recent call last\)", line):
                if len(problems) < 10:
                    problems.append(f"{file}:{meta['line']} 发现异常，先检查失败进程")
    if len(attempts - {None}) > 1:
        raise ValueError("日志包含多次重启，请指定 --attempt 或单个作业目录")
    return dict(ranks=sorted(ranks), world_sizes=sorted(worlds), metrics=metrics, streams=list(streams.values()),
                problems=problems)


def analyze(args):
    root = args.project.resolve()
    script, config = args.script, args.config
    unresolved_scripts = []
    inventory = source_review.review(root, args.entry)
    if args.framework == "generic" and (args.recipe_module or args.recipe_name):
        raise ValueError("generic 模式不能选择 TorchTitan 配方")
    if root.is_file():
        if root.suffix.lower() in {".toml", ".json", ".yaml", ".yml"}:
            config = root
        elif root.suffix != ".py":
            script = root
        root = root.parent
    elif not root.is_dir():
        raise ValueError("指定的工程路径不存在")
    elif not script:
        scripts = logs.files(root, script_candidate)
        if len(scripts) > 1 and (args.entry or args.log or config or args.accounting):
            unresolved_scripts = scripts
        else:
            script = choose(scripts, "--script")
    issues, warnings, details, application = [], [], [], []
    result = dict(schema="training-preflight/project/v1", details=details, blockers=issues, warnings=warnings)
    if unresolved_scripts:
        result["script_candidates"] = [str(p) for p in unresolved_scripts[:12]]
        warnings.append("多个启动入口均可能适用，仅检查独立提供的材料。核实后通过 --script 选择")
        details.extend(f"待确认启动入口　{p}" for p in unresolved_scripts[:4])
    result["source_review"] = inventory
    details.extend(source_review.describe(inventory))
    if inventory["python_candidates"]:
        warnings.append("源码位置仅供阅读，需沿真实调用链核实配置覆盖、设备、取数与更新")
    if inventory["partial"]:
        warnings.append("源码清单受扫描上限或解析失败影响。可用 --entry 缩小到已确认入口")
    worlds = {}
    if args.world_size is not None:
        worlds["--world-size"] = preflight.integer(args.world_size, "world_size")
    if args.launcher_line is not None and not script:
        raise ValueError("--launcher-line 需要明确的启动脚本，请同时指定 --script")
    if script:
        job = launch.analyze(argparse.Namespace(script=script, devices_per_node=args.devices_per_node,
                                                application=application, launcher_line=args.launcher_line))
        result.update(script=str(script), launch=job)
        issues.extend(job["issues"])
        warnings.extend(job["unverified"])
        details.append(f"{script}　{job['summary']}")
        if job["entry"]:
            details.append(f"启动入口　{script}:{job['selected_line']}　{job['entry']}")
        elif len(job["candidates"]) > 1:
            details.extend(f"启动候选　{script}:{c['line']}　{c['kind']}" for c in job["candidates"][:12])
        if job["estimated_workers"]:
            worlds["launcher"] = job["estimated_workers"]
        if application and not config:
            config = referenced(root, script, application)
        if application and application[0].endswith(".py") and "$" not in application[0]:
            if not any((base / application[0]).is_file() for base in (root, script.parent)):
                warnings.append("未在工程根目录或脚本所在目录找到训练入口，请核对工作目录和容器挂载")
    elif not unresolved_scripts:
        warnings.append("缺少可识别的启动脚本，未核对实际启动器")
    # A section named training or parallelism says nothing about the implementation.
    titan_entry = bool(application and application[0] in {"torchtitan.train", "torchtitan/train.py"})
    explicit_recipe = bool(args.recipe_module or args.recipe_name)
    titan = args.framework == "torchtitan" or (args.framework == "auto" and (titan_entry or explicit_recipe))
    result["adapter"] = "torchtitan" if titan else "generic"
    result["adapter_source"] = ("explicit" if args.framework != "auto" or explicit_recipe else
                                "entrypoint" if titan else "no_framework_assumed")
    details.append("配置检查　" + ("TorchTitan" if titan else "通用字段"))
    doc = {}
    if not config and titan:
        doc, config = project_config.resolve_titan(root, application, args, warnings)
    if not config and args.project.is_dir() and not (args.recipe_module or args.recipe_name):
        candidates = logs.files(root, recipe_candidate)
        if candidates:
            result["config_candidates"] = [str(p) for p in candidates[:12]]
            warnings.append("存在未证实被启动命令引用的配置文件，未将其作为生效值。核实后可选 --config")
            details.extend(f"候选配置　{p}" for p in candidates[:4])
    if config and config.suffix.lower() == ".py" and not doc and not titan:
        warnings.append("Python 配置需沿调用链读取，未执行配置。可用 --entry 定位代码")
    if config:
        result["config"] = str(config)
        if config.stat().st_size > 8 * 2**20:
            raise ValueError("配置超过 8 MiB，请确认输入是配方文件")
        raw = config.read_bytes()
        if config.suffix.lower() in (".yaml", ".yml"):
            doc = project_config.yaml_recipe(raw)
        elif config.suffix.lower() != ".py":
            doc = preflight.parse(raw, config.suffix.lower() == ".toml")
        if "world_size" in doc:
            worlds["config"] = preflight.integer(doc["world_size"], "world_size")
    if args.log:
        seen = result["observed"] = observe(args.log, args.attempt, args.field)
        details.append(f"日志可见全局 Rank {len(seen['ranks'])} 个，训练指标 {seen['metrics']} 行")
        if len(seen["world_sizes"]) > 1:
            issues.append("日志记录了多个 world size，请核对弹性重启")
        elif seen["world_sizes"]:
            worlds["log"] = preflight.integer(seen["world_sizes"][0], "world_size")
        issues.extend(seen["problems"])
        if not seen["metrics"]:
            warnings.append("日志没有可识别的训练指标")
        for stream in seen["streams"][:10]:
            first = stream["first"]
            details.append(f"{logs.where(first)} 首条可见训练指标 step {first['step']}")
        warnings.append("日志步号不能证明参数已更新，采样间隔内的首次更新时刻未知")
    else:
        warnings.append("尚未核对运行日志")
    if not (config or script or args.log or args.accounting or inventory["python_candidates"]
            or inventory["launchers"] or inventory["manifests"] or result.get("config_candidates")):
        raise ValueError("未发现启动脚本或支持的配方，请明确给出 --script、--config 或 --log")
    result["world_sources"] = worlds
    if len(set(worlds.values())) > 1:
        issues.append("进程数不一致 " + str(worlds))
    world = next(iter(worlds.values()), None)
    if world and not issues and args.log:
        ranks = seen["ranks"]
        if any(r >= world for r in ranks):
            issues.append("日志存在超出 world size 的 Rank")
        if len(ranks) != world:
            warnings.append(f"全局 Rank 覆盖 {len(ranks)}/{world}，日志未打印不代表缺席")
    if not world:
        warnings.append("world size 未知，用 --world-size 提供生效的全局进程数")
    elif len(set(worlds.values())) == 1:
        if config and titan and ("parallelism" in doc or "training" in doc):
            recipe = preflight.inspect(raw, world, document=doc)
            if config.suffix == ".py":
                recipe["file_only"] = True
            if any(t.startswith(("--training.", "--parallelism.")) for t in application):
                warnings.append("启动命令含配方覆盖参数，文件值不能代表最终配置")
                recipe["file_only"] = True
        else:
            if not titan and ("training" in doc or "parallelism" in doc):
                warnings.append("自定义嵌套配置未套用框架约束。沿源码核对并行组和批量，确认使用 TorchTitan 后可指定 --framework torchtitan")
            recipe = simple_batch(application, doc, world, args.data_replicas, issues, warnings)
        if recipe:
            result["recipe"] = recipe
            for item in recipe["blockers"]:
                (warnings if recipe.get("file_only") else issues).append(item["field"] + " " + item["reason"])
            warnings.extend(f"{i['field']} {i['reason']}" for i in recipe["unverified"] if i["field"] != "short_run")
            mesh = recipe.get("mesh")
            if mesh:
                details.append(f"全局进程 {world}，独立数据副本 {mesh['dp']}，TP {mesh['tp']}，CP {mesh['cp']}，"
                               f"PP {mesh['pp']}，EP {mesh['ep']}")
            for key, label in (("global_samples", "全局样本数"), ("global_slots", "全局 token 槽位"),
                               ("accumulation", "每次更新的梯度累积次数")):
                if recipe["batch"].get(key) is not None:
                    details.append(f"{label}　{recipe['batch'][key]}")
        else:
            warnings.append("未发现支持的批量配置或并行参数")
    if args.devices is not None and args.devices < 1:
        raise ValueError("--devices 需要正整数")
    if args.accounting:
        if not args.job:
            raise ValueError("--accounting 需要 --job，对应 sacct JobIDRaw")
        devices = args.devices or result.get("launch", {}).get("devices")
        timeline = result["startup"] = startup.analyze(
            argparse.Namespace(timeline=args.accounting, job=args.job, devices=devices))
        details.extend(timeline["details"])
        if args.log and timeline["start"] and args.clocks_aligned:
            start = datetime.fromisoformat(timeline["start"])
            for stream in seen["streams"]:
                first = stream["first"]
                if not first.get("time"):
                    continue
                logged = datetime.fromisoformat(first["time"].replace("Z", "+00:00").replace(",", "."))
                if (start.tzinfo is None) != (logged.tzinfo is None):
                    warnings.append("调度记录与日志时区基准不同，未相减")
                    continue
                seconds = (logged - start).total_seconds()
                if seconds < 0:
                    warnings.append("日志早于分配时间，请核实时间基准及作业编号")
                    continue
                stream["start_to_first_metric_s"] = seconds
                details.append(f"{logs.where(first)} 从资源分配到首条指标 {seconds:g} 秒")
        elif args.log:
            warnings.append("未确认调度和日志时钟对齐或缺少 Start，保留独立时间线")
    details[:0] = ["冲突　" + msg for msg in issues]
    result.update(status="blocked" if issues else "unverified" if warnings else "checks_passed",
                  summary=f"启动核对完成，{len(issues)} 项冲突，{len(warnings)} 项待确认。")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("project", type=Path, help="工程目录、启动脚本或配置文件")
    for name in ("script", "config", "log", "accounting"):
        parser.add_argument("--" + name, type=Path)
    for name in ("devices-per-node", "world-size", "devices", "data-replicas", "attempt"):
        parser.add_argument("--" + name, type=int)
    parser.add_argument("--launcher-line", type=int, help="选择启动命令在原脚本中的首行，行号从 1 开始")
    parser.add_argument("--entry", type=Path, help="限定源码导航范围，不执行文件")
    parser.add_argument("--framework", choices=("auto", "generic", "torchtitan"), default="auto",
                        help="默认根据启动入口启用专项检查，无法判断时保留通用检查")
    parser.add_argument("--recipe-module", help="TorchTitan 配方模块名")
    parser.add_argument("--recipe-name", help="TorchTitan 配置函数名")
    parser.add_argument("--job", help="sacct JobIDRaw")
    parser.add_argument("--clocks-aligned", action="store_true")
    parser.add_argument("--json", action="store_true")
    logs.add_fields(parser, targets={"phase", "loss", "grad_norm", "step_s", "step_ms", "step_us", "tps", "world_size"})
    args = parser.parse_args()
    if args.field and not args.log:
        parser.error("--field 仅用于 --log 指定的原始日志")
    try:
        result = analyze(args)
        logs.report(result, args.json)
        return 1 if result["blockers"] else 0
    except (ValueError, OSError, OverflowError, RecursionError, csv.Error, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    raise SystemExit(main())
