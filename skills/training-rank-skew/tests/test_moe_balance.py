import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/balance.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import balance as target


class MoeBalanceTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-rank-skew/experts/v1")
        return data

    def test_skew(self):
        rows = self.invoke(EXAMPLE / "router.csv", "--experts", 4, "--ep", 2, "--tokens", 100, "--top-k", 2)["groups"]
        self.assertEqual(rows[0]["expert_max_mean"], 1.8)
        self.assertEqual(rows[0]["rank_max_mean"], 1)
        self.assertEqual(rows[1]["accepted_by_rank"], [130, 50])
        self.assertAlmostEqual(rows[1]["drop_fraction"], 0.1)

    def test_missing(self):
        self.invoke(EXAMPLE / "router.csv", "--experts", 5, "--ep", 2, code=2)
        self.invoke(EXAMPLE / "router.csv", "--experts", 4, "--ep", 2, "--tokens", 80, "--top-k", 2, code=2)
