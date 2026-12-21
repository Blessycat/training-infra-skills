import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]


class Debug(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.log = self.root / "train.log"
        self.log.write_text("[rank0] step: 1 loss: 2.0 grad_norm: 0.25\n"
                            "[rank0] step: 2 loss: 1.0 grad_norm: 0.25\n"
                            "[rank0] step: 4 loss: nan grad_norm: 5 lr: 0.2 loss_scale: 128 skipped_updates: 1\n")

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/debug.py"), *map(str, args), "--json"],
                           cwd=self.root, capture_output=True, text=True)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if not code else p.stderr

    def test_log_and_grad_norm(self):
        hit, = self.cli(self.root)["events"]
        self.assertEqual(hit["kind"], "nonfinite")
        self.assertEqual(hit["previous"]["step"], 2)
        self.assertEqual(hit["observed"]["skipped"], 1)
        self.assertEqual(hit["observed"]["loss_scale"], 128)
        hit, = self.cli(self.log, "--metric", "grad_norm", "--history", 2, "--factor", 5)["events"]
        self.assertEqual(hit["baseline"], 0.25)
        self.assertEqual(hit["observed"]["line"], 3)
        self.cli(self.log, "--absolute", 1, code=2)

    def test_log_pair(self):
        path = self.root / "b.log"
        path.write_text("[rank0] step: 2 loss: 1.04\n[rank0] step: 4 loss: 1.1\n")
        r = self.cli(self.log, "--compare", path, "--atol", 0.1, "--rtol", 0)
        self.assertEqual(r["only_a"], [1])
        self.assertEqual(r["first_issue"]["kind"], "nonfinite")
        self.assertEqual(r["first_issue"]["step"], 4)
        self.cli(self.root, "--compare", path, "--atol", 0, "--rtol", 0, code=2)

    def test_native_hf(self):
        path = self.root / "trainer_state.json"
        path.write_text('{"log_history": [{"step": 8, "loss": 1.01}, {"step": 16, "loss": 9.0}]}')
        hit, = self.cli(path, "--metric", "loss", "--absolute", 3)["events"]
        self.assertEqual(hit["observed"]["history_index"], 1)

    def test_tensor_pair(self):
        r = self.cli(SKILL / "examples/ref.jsonl", "--compare", SKILL / "examples/new.jsonl",
                     "--tensors", "--atol", 0, "--rtol", 0)
        self.assertIsNotNone(r["first_issue"])
