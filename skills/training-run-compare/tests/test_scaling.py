import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/scaling.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import scaling as target


class ScalingTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-run-compare/scaling/v1")
        return data

    def test_scaling(self):
        r = self.invoke(EXAMPLE / "sweep.csv", "--base", 8, "--mode", "strong")
        self.assertEqual(r["sizes"][-1]["efficiency"], 0.5)
        self.invoke(EXAMPLE / "sweep.csv", "--base", 8, "--mode", "weak", code=2)

    def test_weak(self):
        p = self.tmp / "sweep"
        p.write_text("devices,trial,units,seconds,controls,unit\n2,a,20,4,c,s\n4,a,40,4,c,s\n")
        r = self.invoke(p, "--base", 2, "--mode", "weak")
        self.assertEqual(r["sizes"][-1]["efficiency"], 1)
