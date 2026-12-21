import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/shards.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import shards as target


class CheckpointAuditTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-checkpoint-audit/v1")
        return data

    def write(self, data, payload=b"abcd"):
        self.index = self.tmp / "index.json"
        self.index.write_text(json.dumps({"weight_map": {"w": "a.safetensors"}}))
        raw = json.dumps(data).encode()
        (self.tmp / "a.safetensors").write_bytes(len(raw).to_bytes(8, "little") + raw + payload)

    def test_small(self):
        self.write({"w": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}})
        self.assertFalse(self.invoke(self.index)["issues"])
        self.write({"w": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}}, b"")
        self.assertTrue(self.invoke(self.index)["issues"])

    def test_missing_and_mapping(self):
        self.assertIn("缺少", self.invoke(EXAMPLE / "model.safetensors.index.json")["issues"][0])
        self.write({"q": {"shape": [1], "dtype": "F16", "data_offsets": [1, 3]}})
        self.assertGreaterEqual(len(self.invoke(self.index)["issues"]), 3)

    def test_outside_tree(self):
        self.index = self.tmp / "index.json"
        self.index.write_text('{"weight_map":{"w":"../bad.safetensors"}}')
        self.invoke(self.index, code=2)
