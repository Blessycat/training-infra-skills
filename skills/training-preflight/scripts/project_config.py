"""Conservative extraction of selected literal fields. No target module imports or shell evaluation."""
import ast
from pathlib import Path
import re

import launch


FIELDS = {
    "training": {"num_tokens_per_microbatch_per_dp_rank", "num_tokens_per_train_step",
                 "local_batch_size", "global_batch_size", "seq_len", "debug_moe_force_load_balance"},
    "parallelism": {"data_parallel_replicate_degree", "data_parallel_shard_degree", "tensor_parallel_degree",
                    "context_parallel_degree", "pipeline_parallel_degree", "expert_parallel_degree",
                    "expert_tensor_parallel_degree", "enable_sequence_parallel", "num_pp_microbatches",
                    "pipeline_parallel_microbatch_size"},
}
CLASSES = {"training": ("configs.py", "TrainingConfig"), "parallelism": ("parallelism.py", "ParallelismConfig")}


def yaml_recipe(raw):
    try:
        import yaml
    except ImportError as exc:
        raise ValueError("YAML 配置需要 PyYAML 6+，其他输入不需要") from exc

    class UniqueLoader(yaml.SafeLoader):
        def compose_node(self, parent, index):
            if self.check_event(yaml.AliasEvent):
                raise ValueError("请使用不含别名的最终生效 YAML 配置")
            return super().compose_node(parent, index)

        def construct_mapping(self, node, deep=False):
            data = super().construct_mapping(node, deep=deep)
            if len(data) != len(node.value):
                raise ValueError("YAML 含重复字段")
            return data

    try:
        doc = yaml.load(raw, Loader=UniqueLoader)
    except yaml.YAMLError as exc:
        raise ValueError("YAML 配置不能静态读取，检查语法或自定义类型") from exc
    if not isinstance(doc, dict):
        raise ValueError("YAML 顶层需要配置映射")
    return doc


def literal(expr):
    if isinstance(expr, ast.Constant) and type(expr.value) in (int, bool):
        return expr.value
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub) and isinstance(expr.operand, ast.Constant):
        if type(expr.operand.value) is int:
            return -expr.operand.value
    return None


def parse_file(path, root):
    if not path.resolve().is_relative_to(root) or not path.is_file() or path.stat().st_size > 2**21:
        raise ValueError("Python 配方需要位于指定工程内，文件不超过 2 MiB")
    try:
        return ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    except SyntaxError as exc:
        raise ValueError(f"当前 Python 不能解析 {path.name} 第 {exc.lineno} 行") from exc


def defaults(root, section):
    file, name = CLASSES[section]
    path = root / "torchtitan" / "config" / file
    if not path.is_file():
        return {}
    tree = parse_file(path, root)
    values = {}
    for cls in tree.body:
        if not isinstance(cls, ast.ClassDef) or cls.name != name:
            continue
        for node in cls.body:
            if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                key = node.target.id
                value = literal(node.value)
                if key in FIELDS[section] and value is not None:
                    values[key] = value
    return values


def python_recipe(root, module, function, issues):
    if not re.fullmatch(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*", module) or not function.isidentifier():
        raise ValueError("Python 配方需要模块名和函数名")
    stem = root.joinpath(*module.split("."))
    paths = [p for p in (stem.with_suffix(".py"), stem / "__init__.py") if p.is_file()]
    if len(paths) != 1:
        issues.append(f"在指定工程中无法唯一解析模块 {module}")
        return {}, None
    path = paths[0]
    tree = parse_file(path, root)
    funcs = [x for x in tree.body if isinstance(x, ast.FunctionDef) and x.name == function]
    if len(funcs) != 1:
        issues.append(f"{path.name} 未找到唯一定义 {function}")
        return {}, path
    fn = funcs[0]
    direct = [t for t in fn.body if isinstance(t, ast.Return) and isinstance(t.value, ast.Call)]
    if len(direct) != 1 or fn.decorator_list:
        issues.append("配置由装饰器、继承或分支构建，未推断最终值")
        return {}, path
    result = {}
    for kw in direct[0].value.keywords:
        section = kw.arg
        if section not in FIELDS:
            continue
        expr = kw.value
        if isinstance(expr, ast.Name):
            assignments = [node for node in ast.walk(fn) if isinstance(node, ast.Assign)
                           and any(isinstance(target, ast.Name) and target.id == expr.id for target in node.targets)]
            if len(assignments) == 1:
                if assignments[0] not in fn.body:
                    issues.append(f"{section} 位于条件分支，按可见构造函数检查")
                expr = assignments[0].value
        if not isinstance(expr, ast.Call) or getattr(expr.func, "id", None) != CLASSES[section][1]:
            issues.append(f"{section} 由动态逻辑构造，未推断默认值")
            continue
        if expr.args or any(item.arg is None for item in expr.keywords):
            issues.append(f"{section} 含位置参数或动态解包，无法核实字段覆盖关系")
            continue
        values = defaults(root, section)
        for item in expr.keywords:
            if item.arg not in FIELDS[section]:
                continue
            number = literal(item.value)
            if number is not None:
                values[item.arg] = number
            else:
                values.pop(item.arg, None)
                issues.append(f"{path.name}:{item.value.lineno} {section}.{item.arg} 依赖运行时计算")
        result[section] = values
    issues.append(f"静态读取 {module}.{function}，未执行配置函数或模型工厂")
    return result, path


def resolve_titan(root, application, args, warnings):
    module = args.recipe_module or launch.value(application, "--module")
    name = args.recipe_name or launch.value(application, "--config")
    if module and name and "$" not in module+name and (args.recipe_module or
            module.startswith("torchtitan") or any("torchtitan" in option for option in application)):
        return python_recipe(root, module, name, warnings)
    if args.recipe_module or args.recipe_name:
        raise ValueError("明确指定 --recipe-module 和 --recipe-name")
    return {}, None
