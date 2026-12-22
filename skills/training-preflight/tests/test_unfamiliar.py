"""Unfamiliar projects must remain inspectable without adopting a framework's defaults."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

S = Path(__file__).resolve().parents[1]


class Review(unittest.TestCase):
    def setUp(self):
        box = tempfile.TemporaryDirectory()
        self.addCleanup(box.cleanup)
        self.root = Path(box.name)
        self.code = self.root / "engine.py"
        self.code.write_text("from pathlib import Path\nPath('BAD').touch()\n"
                             "def train_step(opt):\n    opt.step()\n"
                             "if __name__ == '__main__':\n    args = parse_args()\n"
                             "    log('sensitive literal')\n    init_process_group()\n")
        self.config = self.root / "custom.json"
        self.config.write_text('{"training":{"local_batch_size":2},"parallelism":{"policy":"internal"},'
                               '"checkpoint":{"enable":false},"comm":{"backend":"fake"}}')

    def check(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(S / "scripts/project.py"), *map(str, args), "--json"],
                           cwd=self.root, capture_output=True, text=True)
        self.assertEqual(p.returncode, code, p.stderr + p.stdout)
        self.assertFalse((self.root / "BAD").exists())
        self.assertNotIn("sensitive literal", p.stdout + p.stderr)
        return json.loads(p.stdout) if code != 2 else p.stderr

    def test_direct_python_and_project(self):
        (self.root / "pyproject.toml").touch()
        (self.root / "serve.sh").write_text("myrunner start engine.py --settings custom.json")
        for path in (self.code, self.root):
            item = self.check(path)
            self.assertEqual(item["status"], "unverified")
            self.assertNotIn("launch", item)
            self.assertEqual(item["adapter"], "generic")
            self.assertFalse(item["world_sources"])
            sites = item["source_review"]["sites"]
            self.assertIn((4, "opt.step"), [(s["line"], s["symbol"]) for s in sites])
            self.assertEqual({s["kind"] for s in sites}, {"entry", "config", "report", "distributed", "update"})
        self.assertEqual(item["source_review"]["manifests"], [str(self.root / "pyproject.toml")])

    def test_common_fields_do_not_select_a_framework(self):
        (self.root / "job.sh").write_text("torchrun --standalone --nproc-per-node=2 engine.py --config custom.json\n")
        result = self.check(self.root)
        self.assertEqual(result["world_sources"], {"launcher": 2})
        self.assertEqual(result["adapter"], "generic")
        self.assertNotIn("recipe", result)
        self.assertFalse(result["blockers"])
        explicit = self.check(self.root, "--framework", "torchtitan", code=1)
        self.assertTrue(any("comm.backend" in item for item in explicit["blockers"]))

    def test_entrypoint_and_explicit_generic(self):
        (self.root / "job.sh").write_text("torchrun --standalone --nproc-per-node=2 -m torchtitan.train --config custom.json\n")
        self.assertEqual(self.check(self.root, code=1)["adapter_source"], "entrypoint")
        generic = self.check(self.root, "--framework", "generic")
        self.assertFalse(generic["blockers"])
        self.assertEqual(generic["adapter_source"], "explicit")

    def test_bounded_source_and_scope(self):
        (self.root / "broken.py").write_text("broken.\n")
        (self.root / "link.py").symlink_to(self.code)
        item = self.check(self.root)["source_review"]
        self.assertTrue(item["partial"])
        self.assertEqual(item["python_candidates"], 2)
        self.assertEqual(item["skipped"][0]["reason"], "SyntaxError")
        narrowed = self.check(self.root, "--entry", self.code)["source_review"]
        self.assertFalse(narrowed["partial"])
        self.assertIn("--entry", self.check(self.root, "--entry", __file__, code=2))

    def test_direct_python_entry_and_ignored_neighbor(self):
        (self.root / "example.json").write_text('{"train_batch_size":16,"world_size":256}')
        self.config.write_text('{"world_size":4,"training":{"precision":"custom"}}')
        script = self.root / "start.sh"
        for application, entry in (("python -u engine.py", "engine.py"), ("python3 -B -m engine", "engine"),
                                   ("srun python3.11 engine.py", "engine.py")):
            script.write_text("CFG=custom.json\n" + application + " --config=$CFG --key not_exported\n")
            result = self.check(self.root)
            self.assertEqual(result["launch"]["entry"], entry)
            self.assertEqual(result["world_sources"], {"config": 4})
            self.assertEqual(result["adapter"], "generic")
            self.assertTrue(result["config"].endswith("custom.json"))
            self.assertNotIn("not_exported", str(result))
        script.write_text("python engine.py --config=$DYNAMIC\n")
        result = self.check(self.root, "--world-size", "4")
        self.assertEqual(result["world_sources"], {"--world-size": 4})
        self.assertNotIn("config", result)
        self.assertEqual(len(result["config_candidates"]), 1)
        self.assertFalse(result["blockers"])

    def test_launchers_are_not_ranked_by_framework(self):
        local = self.root / "local.sh"
        local.write_text("exec python engine.py --config custom.json\n")
        (self.root / "example.sh").write_text("echo torchrun --help\n")
        self.assertEqual(self.check(".")["launch"]["entry"], "engine.py")
        other = self.root / "cluster.sbatch"
        other.write_text("torchrun --standalone --nproc-per-node=8 -m torchtitan.train --config custom.json\n")
        self.assertIn("--script", self.check(".", code=2))
        logfile = self.root / "train.out"
        logfile.write_text("rank=0 world_size=4 step=4 loss=1\n")
        partial = self.check(".", "--log", logfile)
        self.assertNotIn("launch", partial)
        self.assertEqual(partial["world_sources"], {"log": 4})
        self.assertEqual(partial["adapter"], "generic")
        self.assertEqual(set(partial["script_candidates"]), {str(local), str(other)})
        self.assertTrue(any("--script" in w for w in partial["warnings"]))
        chosen = self.check(".", "--script", local, "--log", logfile)
        self.assertEqual(chosen["launch"]["entry"], "engine.py")
        self.assertEqual(chosen["observed"]["metrics"], 1)

    def test_mixed_workflow_preserves_ambiguity(self):
        script = self.root / "multi.sh"
        script.write_text("python engine.py\ntorchrun --standalone --nproc-per-node=8 "
                          "-m torchtitan.train --config custom.json\n")
        result = self.check(self.root)
        self.assertEqual(result["adapter"], "generic")
        self.assertIsNone(result["launch"]["entry"])
        self.assertEqual(result["world_sources"], {})
        self.assertNotIn("config", result)
        self.assertEqual(result["launch"]["candidates"], [{"line": 1, "kind": "python"},
                                                           {"line": 2, "kind": "torchrun"}])
        first = self.check(self.root, "--launcher-line", 1)
        self.assertEqual(first["launch"]["entry"], "engine.py")
        self.assertEqual(first["adapter"], "generic")
        second = self.check(self.root, "--launcher-line", 2, code=1)
        self.assertEqual(second["world_sources"], {"launcher": 8})
        self.assertEqual(second["adapter_source"], "entrypoint")

    def test_same_launcher_and_physical_lines(self):
        (self.root / "job.sh").write_text("#!/bin/bash\npython prep.py \\\n  --format xyz\n"
                                          "exec python engine.py --config custom.json\n")
        choices = self.check(".")["launch"]["candidates"]
        self.assertEqual([c["line"] for c in choices], [2, 4])
        self.assertIn("--launcher-line", self.check(".", "--launcher-line", 3, code=2))
        selected = self.check(".", "--launcher-line", 4)
        self.assertEqual(selected["launch"]["entry"], "engine.py")
        self.assertEqual(selected["launch"]["selected_line"], 4)
        self.assertEqual(selected["config"], str(self.config))
