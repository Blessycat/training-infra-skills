import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/resume.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import resume as target


class ResumeCheckTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-resume-check/v1")
        return data

    def pair(self, **changes):
        source = EXAMPLE / "continuous.json"
        row = {**json.loads(source.read_text()), "loaded": True, **changes}
        path = self.tmp / "next.json"
        path.write_text(json.dumps({k: v for k, v in row.items() if v is not None}))
        return self.invoke(source, path)

    def test_optimizer(self):
        r = self.invoke(EXAMPLE / "continuous.json", EXAMPLE / "resumed.json")
        self.assertEqual(r["progress"], "match")
        self.assertIn("optimizer_dtype", r["differences"])
        self.assertEqual(r["update"], "different")

    def test_sample_and_hidden_state(self):
        self.assertEqual(self.pair()["update"], "match")
        self.assertEqual(self.pair(sample_digest="other")["progress"], "different")
        self.assertEqual(self.pair(rng_digest=None)["update"], "unknown")
        self.assertEqual(self.pair(loaded=False)["update"], "different")

    def test_contract(self):
        self.assertEqual(self.pair(world_size=4)["update"], "different_contract")
        self.assertEqual(self.pair(mode="weights")["progress"], "different_contract")
