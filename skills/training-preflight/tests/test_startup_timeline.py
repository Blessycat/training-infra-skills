import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/startup.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import startup as target


class StartupTimelineTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-preflight/startup/v1")
        return data

    def test_queue(self):
        r = self.invoke(EXAMPLE / "accounting.txt", "--job", "42", "--devices", 8)
        self.assertEqual(r["queue_s"], 600)
        self.assertAlmostEqual(r["device_hours"], 2 / 3)

    def test_accounting_only(self):
        p = self.tmp / "timeline"
        row = "4,2025-01-01T00:00:00,2025-01-01T00:03:00,2025-01-01T00:04:00\n"
        p.write_text("JobIDRaw,Submit,Start,End\n" + row)
        r = self.invoke(p, "--job", 4, "--devices", 1)
        self.assertFalse(r["reached_update"])
        self.assertIsNone(r["queue_s"])
        p.write_text("JobIDRaw,Submit,Start,End\n" + row * 2)
        self.invoke(p, "--job", 4, "--devices", 1, code=2)
