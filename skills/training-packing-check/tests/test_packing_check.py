import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/packing.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import packing as target


class PackingCheckTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-packing-check/v1")
        return data

    def test_cross_boundary(self):
        r = self.invoke(EXAMPLE / "packs.jsonl", "--labels", "shifted", "--reset-positions")
        self.assertEqual(r["affected"], 1)
        self.assertEqual(r["packs"][0]["targets"], 3)
        flags = r["packs"][1]["examples"]
        self.assertIn([2, "document_boundary"], flags)
        self.assertIn([5, "padding"], flags)
        self.assertIn([3, "position"], flags)

    def test_shift_inside_model(self):
        r = {"input_ids":[10,20,30,40], "labels":[10,20,-100,40], "cu_seqlens":[0,2,4]}
        f = self.tmp / "records"
        f.write_text(json.dumps(r))
        self.assertEqual(self.invoke(f, "--labels", "unshifted")["affected"], 0)
        r["cu_seqlens"] = [0,4,3]
        f.write_text(json.dumps(r))
        self.invoke(f, "--labels", "unshifted", code=2)
