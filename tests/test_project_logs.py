"""An unfamiliar logger shared by seven workflows. Input files remain untouched."""
from pathlib import Path
import gzip
import json
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


def fields(*bindings, side=""):
    return [part for name in bindings for part in ("--field" + side, name)]


class ProjectLogs(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(prefix="other project ")
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.source = self.root / "run.out"
        self.data = "".join(
            f"node_slot={rank} update_id={step} obj={2.0/step} wall={us} used={step*1024} workers=3\n"
            for step in (1, 2, 3) for rank, us in enumerate((20000, 20000, 40000)))
        self.source.write_text(self.data)
        self.ids = fields("step=update_id", "rank=node_slot")

    def cli(self, name, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/toolbox.py"), "run",
                            "training-" + name, *map(str, args), "--json"], cwd=self.root,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, code, p.stderr + p.stdout[:1000])
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if not code else p.stderr

    def test_same_observations(self):
        (self.root / "engine.py").write_text("run_training()\n")
        pre = self.cli("preflight", ".", "--log", self.source, *self.ids, *fields("loss=obj", "world_size=workers"))
        self.assertEqual(pre["world_sources"], {"log": 3})
        self.assertEqual(pre["observed"]["metrics"], 9)
        self.assertEqual(pre["observed"]["ranks"], [0, 1, 2])
        rank = self.cli("rank-skew", self.source, *self.ids, *fields("step_us=wall"), "--ranks", "0,1,2")
        self.assertEqual(rank["timing"]["repeated"][0]["rank"], 2)
        self.assertEqual(rank["timing"]["complete"], [1, 2, 3])
        mem = self.cli("memory-analysis", self.source, "--rank", 2, *self.ids, *fields("memory_mib=used"))
        row, = mem["observed_memory"]
        self.assertEqual(row["highest"], {"step": 3, "gib": 3, "line": 9})
        self.assertIsNone(row["device"])
        self.assertEqual(self.source.read_text(), self.data)

    def test_group_size_before_first_update(self):
        self.source.write_text('{"workers":3,"slot":0}\n{"slot":0,"i":1,"obj":2.0}\n')
        pre = self.cli("preflight", ".", "--log", self.source,
                       *fields("world_size=workers", "step=i", "rank=slot", "loss=obj"))
        self.assertEqual(pre["world_sources"], {"log": 3})
        self.assertEqual(pre["observed"]["metrics"], 1)
        self.source.write_text('{"world_size":4,"rank":0}\n')
        pre = self.cli("preflight", ".", "--log", self.source)
        self.assertEqual(pre["world_sources"], {"log": 4})
        self.assertEqual(pre["observed"]["metrics"], 0)

    def test_phases_do_not_leak_into_steady_comparisons(self):
        phases = ["warmup", "STEADY", "EVAL", "checkpoint", "export", "steady", "steady"]
        self.source.write_text("".join(f"u={i} mode={phase} time=20 ms\n"
                                       for i, phase in enumerate(phases, 1)))
        other = self.root / "raw.jsonl"
        other.write_text("".join(json.dumps(dict(step=i, phase=phase, step_ms=20)) + "\n"
                                 for i, phase in enumerate(phases, 1)))
        observed = self.cli("preflight", ".", "--log", self.source,
                            *fields("step=u", "phase=mode", "step_ms=time"))["observed"]
        self.assertEqual(observed["metrics"], 6)
        result = self.cli("run-compare", other, self.source,
                          *fields("step=u", "phase=mode", "step_ms=time", side="-b"))
        self.assertEqual(result["window"]["common"], [2, 6, 7])
        self.assertEqual(result["median_time_change_pct"], 0)

    def test_local_failure(self):
        self.source.write_text(self.data + "node_slot=2 INTERNAL_PIPE_STOP sensitive_text\n")
        result = self.cli("failure-triage", self.source, *self.ids, "--error-marker", "INTERNAL_PIPE_STOP")
        ev, = result["logs"]["events"]
        self.assertEqual((ev["kind"], ev["rank"], ev["line"], ev["last_step"]), ("project_marker", 2, 10, 3))
        self.assertNotIn("sensitive_text", str(result))
        self.assertIsNone(result["logs"]["first_observed"])

    def test_compare_against_a_different_logger(self):
        other = self.root / "run.tsv.gz"
        with gzip.open(other, "wt") as out:
            out.write("worker\tu\tcost\tmillis\n0\t1\t2\t10\n0\t2\t1\t10\n0\t3\t4\t10\n")
        aliases = [*self.ids, *fields("loss=obj"), *fields("rank=worker", "step=u", "loss=cost", side="-b")]
        diff = self.cli("numerics-debug", self.source, "--compare", other, "--rank", 0,
                        "--rtol", 0, "--atol", 0, *aliases)
        self.assertEqual(diff["first_issue"]["step"], 3)
        self.assertTrue(diff["first_issue"]["source_b"].endswith(":4"))
        ab = self.cli("run-compare", self.source, other, "--rank-a", 0, "--rank-b", 0, *aliases,
                      *fields("step_us=wall"), *fields("step_ms=millis", side="-b"))
        self.assertEqual(ab["window"]["common"], [1, 2, 3])
        self.assertAlmostEqual(ab["median_time_change_pct"], -50)
        self.assertEqual(self.source.read_text(), self.data)

    def test_resume_marker_and_nested_paths(self):
        right = self.root / "recovered.jsonl"
        right.write_text('{"worker":0,"info":"RESTORED_OK"}\n'
                         '{"worker":0,"tick":2,"train":{"obj":1.0}}\n'
                         '{"worker":0,"tick":3,"train":{"obj":0.125}}\n')
        result = self.cli("resume-check", self.source, right, "--rank", 0, "--boundary", 1,
                          "--restore-marker", "RESTORED_OK", *self.ids, *fields("loss=obj"),
                          *fields("step=tick", "rank=worker", "loss=train.obj", side="-b"))
        self.assertEqual(result["status"], "unverified")
        self.assertTrue(result["logs"]["same_stream_marker"])
        self.assertEqual(result["logs"]["first_difference"]["step"], 3)
        self.assertEqual(result["logs"]["comparable_steps"], 2)

    def test_contradictions_are_not_silently_accepted(self):
        self.cli("numerics-debug", self.source, *self.ids, *fields("loss=obj", "lr=obj"), code=2)
        self.cli("rank-skew", self.source, *self.ids, *fields("step_s=wall", "step_us=time"), code=2)
        for duration in ("30ms", "30 ms", "30 seconds", "30 ns"):
            self.source.write_text(f"node_slot=1 update_id=1 wall={duration}\n")
            self.assertIn("单位", self.cli("rank-skew", self.source, *self.ids, *fields("step_us=wall"), code=2))
        self.source.write_text('{"tick":1,"n":{"val":2},"n.val":1}\n')
        self.assertIn("嵌套路径", self.cli("numerics-debug", self.source, *fields("step=tick","loss=n.val"), code=2))
        self.source.write_text('[rank2] node_slot=1 update_id=2 obj=2.5\n')
        self.assertIn("冲突", self.cli("numerics-debug", self.source, *self.ids, *fields("loss=obj"), code=2))
