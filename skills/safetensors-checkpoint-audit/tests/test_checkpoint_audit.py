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
        self.assertEqual(data["schema"], "safetensors-checkpoint-audit/v1")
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

    def test_native_paths(self):
        self.write({"w": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}})
        self.assertEqual(self.invoke(self.tmp)["tensors"], 1)
        self.assertEqual(self.invoke(self.tmp / "a.safetensors")["tensor_bytes"], 4)
        self.index.rename(self.tmp / "model.safetensors.index.json")
        self.assertEqual(self.invoke(self.tmp)["mode"], "index")
        (self.tmp / "a.safetensors").unlink()
        self.assertTrue(self.invoke(self.tmp)["issues"])

    def test_cache_boundary(self):
        self.write({"w": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}})
        store = self.tmp / "blobs"
        snapshot = self.tmp / "snapshots/revision"
        store.mkdir()
        snapshot.mkdir(parents=True)
        (self.tmp / "a.safetensors").rename(store / "a")
        self.index.rename(store / "index")
        (snapshot / "model.safetensors.index.json").symlink_to(store / "index")
        (snapshot / "a.safetensors").symlink_to(store / "a")
        self.invoke(snapshot, code=2)
        self.assertFalse(self.invoke(snapshot, "--blob-dir", store)["issues"])

    def test_unindexed_parts(self):
        self.write({"w": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}})
        (self.tmp / "a.safetensors").rename(self.tmp / "model-00001-of-00002.safetensors")
        self.assertTrue(self.invoke(self.tmp)["issues"])

    def test_reference_headers_and_corruption(self):
        self.write({"w": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}})
        ref = self.tmp / "expected.safetensors"
        (self.tmp / "a.safetensors").rename(ref)
        self.write({"w": {"shape": [1], "dtype": "F32", "data_offsets": [0, 4]}})
        delta = self.invoke(self.index, "--reference", ref)["comparison"]
        self.assertEqual(delta["status"], "different")
        self.assertEqual(delta["changed"][0]["fields"], ["shape", "dtype"])
        self.assertEqual(delta["changed"][0]["current"]["shard"], "a.safetensors")
        self.assertEqual(self.invoke(ref, "--reference", ref)["comparison"]["status"], "observed_headers_match")
        self.write({"new": {"shape": [2], "dtype": "F16", "data_offsets": [0, 4]}})
        diff = self.invoke(self.tmp / "a.safetensors", "--reference", ref)["comparison"]
        self.assertEqual((diff["missing"], diff["extra"]), (["w"], ["new"]))
        ref.write_bytes(b"damaged")
        partial = self.invoke(self.tmp / "a.safetensors", "--reference", ref)["comparison"]
        self.assertEqual(partial["status"], "unverified")
        self.assertNotIn("missing", partial)
