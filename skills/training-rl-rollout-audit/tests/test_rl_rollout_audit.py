import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/rollouts.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import rollouts as target


class RlRolloutAuditTests(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.tmp = Path(work.name)

    def invoke(self, *args, code=0):
        cmd = [sys.executable, "-B", str(SCRIPT), *map(str, args), "--json"]
        p = subprocess.run(cmd, text=True, capture_output=True, cwd=self.tmp)
        self.assertEqual(p.returncode, code, p.stderr)
        if code:
            self.assertFalse(p.stdout)
            self.assertNotIn("Traceback", p.stderr)
            return p.stderr
        data = json.loads(p.stdout)
        self.assertEqual(data["schema"], "training-rl-rollout-audit/v1")
        return data

    def test_open_closed(self):
        args = [EXAMPLE / "events.jsonl", "--group-size", 2, "--max-lag", 1, "--max-uses", 1]
        a = self.invoke(*args)
        self.assertEqual(a["pending"], ["b", "c"])
        self.assertEqual(len(a["violations"]), 3)
        self.assertEqual(len(self.invoke(*args, "--closed")["violations"]), 6)

    def test_replay(self):
        r = self.invoke(EXAMPLE / "events.jsonl", "--group-size", 2, "--max-lag", 3, "--max-uses", 2)
        self.assertFalse(r["violations"])
