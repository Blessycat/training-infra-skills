import json
from pathlib import Path
import pickle
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import dcp
from state_digest import digest


class NativeResume(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/check.py"), *map(str, args), "--json"],
                           cwd=self.root, capture_output=True, text=True)
        self.assertEqual(p.returncode, code, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if not code else p.stderr

    def test_progress_from_logs_only(self):
        a, b = self.root / "a.log", self.root / "b.log"
        a.write_text("step=30 loss=1\nstep=40 loss=0.9 lr=0.2\n")
        b.write_text("loaded checkpoint-30\nstep=40 loss=0.9 lr=0.3\n")
        result = self.cli(a, b, "--boundary", 30)
        self.assertEqual(result["status"], "unverified")
        self.assertFalse(result["logs"]["first_after_boundary_observed"])
        self.assertEqual(result["logs"]["first_difference"]["changes"], {"lr": [0.2, 0.3]})
        self.assertEqual(result["logs"]["restore_messages"][0]["referenced_step"], 30)

    def test_trainer_progress(self):
        for name, step in (("a", 1), ("b", 3)):
            folder = self.root / name
            folder.mkdir()
            (folder / "trainer_state.json").write_text(json.dumps({"global_step": step}))
        result = self.cli(self.root / "a", self.root / "b")
        self.assertEqual(result["status"], "different_contract")
        self.cli(self.root / "a", self.root / "a", "--after-a", self.root / "b", code=2)
        self.cli(self.root / "a", self.root / "a", "--after-a", self.root / "b",
                 "--after-b", self.root / "b", code=2)

    def test_invalid_metadata_is_inert(self):
        for item in (range(3), {}, "string"):
            with self.assertRaises(ValueError):
                dcp.metadata(pickle.dumps(item))
        self.assertNotEqual(digest([1]), digest((1,)))
        self.assertEqual(digest({1: "a", 2: "b"}), digest({2: "b", 1: "a"}))
