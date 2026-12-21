import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/collectives.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import collectives as target


class CollectiveCheckTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-failure-triage/collectives/v1")
        return data

    def test_sequence_and_missing(self):
        a, b = f"0={EXAMPLE / 'r0.json'}", f"1={EXAMPLE / 'r1.json'}"
        self.assertEqual(self.invoke("--group", 0, a, b)["differences"][0]["seq"], 33)
        r = self.invoke("--group", 0, a)
        self.assertEqual(r["missing_ranks"], [1])
        self.assertFalse(r["differences"])

    def test_shape_and_wrapped_buffers(self):
        p = self.tmp / "r.json"
        row = json.loads((EXAMPLE / "r0.json").read_text())
        row["entries"][0]["input_sizes"] = [[30]]
        row["entries"].append(row["entries"][1])
        p.write_text(json.dumps(row))
        r = self.invoke("--group", 0, f"0={EXAMPLE / 'r0.json'}", f"1={p}")
        self.assertEqual(r["differences"][0]["kind"], "allreduce_shape")
        self.assertEqual(r["incomplete"], [33])
        row["pg_config"]["0"]["ranks"] = [1, 0]
        p.write_text(json.dumps(row))
        self.invoke("--group", 0, f"0={EXAMPLE / 'r0.json'}", f"1={p}", code=2)

    def test_status_uses_local_pg_id(self):
        file = self.tmp / "rank0.json"
        data = json.loads((EXAMPLE / "r0.json").read_text())
        for item in data["entries"]:
            item["pg_id"] = 9
        data["pg_status"] = {
            "0": {"last_enqueued_collective": 200, "last_completed_collective": 200},
            "9": {"last_enqueued_collective": "33", "last_completed_collective": "32",
                  "last_started_collective": "-1"}}
        file.write_text(json.dumps(data))
        r = self.invoke("--group", 0, f"0={file}")
        self.assertEqual(r["progress"]["0"]["last_completed"], 32)
        self.assertIsNone(r["progress"]["0"]["last_started"])
        self.assertEqual(r["pending_ranks"], [0])
        self.assertEqual(r["progress"]["0"]["first_outstanding"], 33)
        data["entries"][0]["pg_id"] = 8
        file.write_text(json.dumps(data))
        r = self.invoke("--group", 0, f"0={file}")
        self.assertIsNone(r["progress"]["0"]["last_completed"])
