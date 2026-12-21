import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/goodput.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import goodput as target


class GoodputTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-goodput/v1")
        return data

    def test_cost(self):
        r = self.invoke(EXAMPLE / "segments.csv")
        self.assertEqual(r["committed_tokens"], 210000)
        self.assertEqual(r["effective_rate"], 210000 / 320)
        self.assertAlmostEqual(r["recorded_device_hours"], (8*200+16*60)/3600)

    def test_holes(self):
        p = self.tmp / "gaps"
        head = "start_s,end_s,devices,kind,tokens\n0,3,8,committed,20\n"
        p.write_text(head + "4,7,8,committed,20\n")
        self.assertIsNone(self.invoke(p)["effective_rate"])
        p.write_text(head + "2,5,8,replay,20\n")
        self.invoke(p, code=2)
