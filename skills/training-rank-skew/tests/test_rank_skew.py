import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/skew.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import skew as target


class RankSkewTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-rank-skew/v1")
        return data

    def run_case(self, n=3, *extra):
        return self.invoke(*(f"{r}={EXAMPLE / ('r%d.csv' % r)}" for r in range(n)),
                           "--ranks", "0,1,2", "--min-extra-us", 1000, "--min-steps", 2, *extra)

    def test_short_collective_is_not_fast(self):
        self.assertEqual(self.run_case()["repeated"],
                         [{"rank": 2, "signal": "late_arrival_candidate", "steps": [10, 12]}])

    def test_absent_peer(self):
        data = self.run_case(2)
        self.assertEqual(len(data["skipped"]), 3)
        self.assertFalse(data["repeated"])

    def test_reused_file(self):
        self.invoke(f"0={EXAMPLE / 'r0.csv'}", f"1={EXAMPLE / 'r0.csv'}",
                    "--ranks", "0,1,2", "--min-extra-us", 1, "--min-steps", 2, code=2)

    def test_leave_one_out_for_ties_and_even_odd_counts(self):
        from statistics import median
        for size in (3, 4, 5, 7, 8, 16, 63, 128):
            rows = {k * 7: (k * 3) % 11 for k in range(size)}
            broad = target.peer_medians(rows)
            exact = {r: median(v for s, v in rows.items() if r != s) for r in rows}
            self.assertEqual(broad, exact)
        many = target.peer_medians({i: i for i in range(8192)})
        self.assertEqual(many[0], 4096)
        self.assertEqual(many[8191], 4095)
