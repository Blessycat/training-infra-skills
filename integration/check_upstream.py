"""Exercise preflight on a pinned, read-only selection from pytorch/torchtitan."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

root = Path(__file__).resolve().parents[1]
project = Path(sys.argv[1]).resolve()
command = [sys.executable, "-B", str(root / "scripts/toolbox.py"), "run", "training-preflight",
           str(project), "--json"]
p = subprocess.run(command, cwd=root, text=True, capture_output=True)
if p.returncode:
    raise SystemExit(p.stderr or p.stdout)
report = json.loads(p.stdout)
test = unittest.TestCase()
test.assertEqual(Path(report["script"]).name, "run_train.sh")
# The upstream wrapper contains a fake-group path as well as its normal training path.
# The name of the project is not enough to decide which one ran.
test.assertIsNone(report["launch"]["selected_line"])
test.assertNotIn("launcher", report["world_sources"])
choices = report["launch"]["candidates"]
test.assertEqual([row["kind"] for row in choices], ["python", "torchrun"])
test.assertEqual([row["line"] for row in choices], [44, 50])
p = subprocess.run([*command, "--launcher-line", str(choices[1]["line"])], cwd=root,
                   text=True, capture_output=True)
if p.returncode:
    raise SystemExit(p.stderr or p.stdout)
report = json.loads(p.stdout)
test.assertEqual(report["launch"]["selected_line"], 50)
test.assertEqual(report["adapter_source"], "entrypoint")
test.assertEqual(report["launch"]["nproc_per_node"], 8)
test.assertEqual(report["world_sources"]["launcher"], 8)
test.assertTrue(report["config"].endswith("torchtitan_recipes/tests/models/llama3.py"))
test.assertEqual(report["recipe"]["mesh"]["dp"], 8)
test.assertEqual(report["status"], "unverified")
test.assertNotIn("global_slots", report["recipe"]["batch"])
test.assertTrue(any("num_tokens_per_microbatch" in w and "运行时计算" in w for w in report["warnings"]))
print("TorchTitan project: branch selection, launch, Python recipe, DP mesh and unresolved dynamic token budget verified")
