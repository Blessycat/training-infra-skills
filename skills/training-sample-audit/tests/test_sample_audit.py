import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/samples.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import samples as target


class SampleAuditTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-sample-audit/v1")
        return data

    def test_redistribute(self):
        r = self.invoke(EXAMPLE / "a.jsonl", EXAMPLE / "b.jsonl", "--dp-a", 2, "--dp-b", 2)
        self.assertEqual(r["updates"][0]["status"], "redistributed")
        self.assertEqual(r["first_changed"], 21)
        self.assertEqual(r["updates"][1]["extra"], 1)

    def test_duplicate_and_gaps(self):
        x = self.tmp / "a"
        line = '{"update":0, "dp":0, "ids":["x","x"]}\n'
        x.write_text(line)
        r = self.invoke(x, x, "--dp-a", 1, "--dp-b", 2)
        self.assertEqual(r["incomplete"], [0])
        x.write_text(line * 2)
        self.invoke(x, x, "--dp-a", 1, "--dp-b", 1, code=2)

    def test_missing_tail_on_both_sides(self):
        sample = EXAMPLE / "a.jsonl"
        pair = [sample, sample, "--dp-a", 2, "--dp-b", 2]
        self.assertFalse(self.invoke(*pair, "--micro-a", 1, "--micro-b", 1)["incomplete"])
        got = self.invoke(*pair, "--micro-a", 2, "--micro-b", 2)
        self.assertEqual(got["incomplete"], [20, 21])
        self.assertIsNone(got["first_changed"])
        self.invoke(*pair, "--micro-a", 0, code=2)

    def rows(self, name, *rows):
        p = self.tmp / name
        p.write_text("".join(json.dumps(row) + "\n" for row in rows))
        return p

    def test_single_run_needs_no_reference_or_token_fields(self):
        p = self.rows("one", dict(update=0, ids=["r", "r", "s"]), dict(update=1, ids=["s"]))
        r = self.invoke(p)
        self.assertEqual(r["window"]["a"], dict(samples=4, unique_ids=2, repeated_occurrences=2,
                                               effective_tokens=None))
        self.assertNotIn("comparison", r["window"])
        self.assertIsNone(r["first_changed"])
        self.assertEqual(r["updates"][1]["lines_a"], [2])

    def test_counts_do_not_identify_samples(self):
        a = self.rows("one", dict(update=7, count=2))
        b = self.rows("two", dict(update=7, ids=[10, 11]))
        r = self.invoke(a, b)
        self.assertEqual(r["updates"][0]["status"], "counts_only")
        self.assertIsNone(r["window"]["comparison"]["missing"])
        self.assertIsNone(r["window"]["a"]["unique_ids"])
        self.assertEqual(self.invoke(b, a)["window"]["comparison"]["count_delta"], 0)
        self.invoke(self.rows("bad", dict(update=7, count=3, ids=[4, 8])), code=2)

    def test_cross_update_movement_is_not_an_interval_loss(self):
        a = self.rows("a", dict(update=0, ids=[1]), dict(update=1, ids=[2]))
        b = self.rows("b", dict(update=0, ids=[2]), dict(update=1, ids=[1]))
        r = self.invoke(a, b)
        self.assertEqual(r["first_changed"], 0)
        self.assertEqual(r["window"]["comparison"]["missing"], 0)
        self.assertEqual(r["window"]["comparison"]["extra"], 0)

    def test_unobserved_updates_and_shard_size(self):
        p = self.rows("one", dict(update=2, count=0), dict(update=4, count=5))
        r = self.invoke(p, "--updates", 1, 5)
        self.assertIsNone(r["window"])
        self.assertEqual(r["missing_ranges"], [[1, 1], [3, 3], [5, 5]])
        self.assertEqual(self.invoke(p, "--updates", 2, 2)["window"]["a"]["samples"], 0)
        self.invoke(EXAMPLE / "a.jsonl", code=2)
        self.invoke(p, "--dp-b", 2, code=2)
