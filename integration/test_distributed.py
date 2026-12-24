"""Real torchrun output directories, distributed CPU training, Kineto and a partitioned DCP."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class DistributedRun(unittest.TestCase):
    def test_two_workers(self):
        tmp = tempfile.TemporaryDirectory(prefix="infra project ")
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "traces").mkdir()
        shutil.copyfile(Path(__file__).with_name("worker.py"), root / "train.py")
        (root / "recipe.toml").write_text(
            "[training]\nlocal_batch_size=4\nglobal_batch_size=8\nseq_len=8\n"
            "[parallelism]\ndata_parallel_replicate_degree=1\ndata_parallel_shard_degree=-1\n"
            "tensor_parallel_degree=1\ncontext_parallel_degree=1\npipeline_parallel_degree=1\n"
            "expert_parallel_degree=1\n")
        flags = ["--standalone", "--nnodes=1", "--nproc-per-node=2", "--log-dir", "logs",
                 "--redirects", "3", "--max-restarts=0", "train.py", "--config", "recipe.toml"]
        (root / "start.sh").write_text("torchrun " + " ".join(flags) + "\n")
        process = subprocess.run([sys.executable, "-B", "-m", "torch.distributed.run", *flags], cwd=root,
                                 env=dict(os.environ, GLOO_SOCKET_IFNAME="lo", OMP_NUM_THREADS="1"),
                                 capture_output=True, text=True, timeout=120)
        if process.returncode:
            errors = "\n".join(f.read_text()[-2500:] for f in (root / "logs").rglob("stderr.log"))
            self.fail(process.stderr[-2500:] + errors)

        def cli(skill, *arguments):
            p = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/toolbox.py"), "run", skill,
                                *map(str, arguments), "--json"], cwd=root, text=True, capture_output=True)
            self.assertEqual(p.returncode, 0, p.stderr + p.stdout[:1000])
            return json.loads(p.stdout)

        preflight = cli("training-preflight", ".", "--log", "logs", "--devices-per-node", 2)
        self.assertEqual(preflight["observed"]["ranks"], [0, 1])
        self.assertEqual(preflight["observed"]["metrics"], 6)
        self.assertEqual(preflight["adapter"], "generic")
        self.assertIn("distributed", {s["kind"] for s in preflight["source_review"]["sites"]})
        self.assertNotIn("recipe", preflight)
        # Our fixture deliberately follows the TorchTitan layout. Check opt-in independently.
        layout = cli("training-preflight", ".", "--devices-per-node", 2, "--framework", "torchtitan")
        self.assertEqual(layout["recipe"]["mesh"]["dp"], 2)
        self.assertEqual(cli("training-failure-triage", "logs", "--world-size", 2)["logs"]["missing"], [])
        self.assertEqual(cli("training-numerics-debug", "logs")["events"], [])
        comparison = cli("training-run-compare", "logs", "logs", "--rank-a", 0, "--rank-b", 0)
        self.assertEqual(comparison["window"]["common"], [1, 2, 3])
        self.assertEqual(comparison["median_time_change_pct"], 0)
        # Compare the original and project-defined records of the very same updates.
        custom_fields = ["rank=node_slot", "step=update_id", "step_us=wall", "loss=objective"]
        mapped = [item for pair in custom_fields for item in ("--field", pair)]
        right = [item for pair in custom_fields for item in ("--field-b", pair)]
        observed = cli("training-preflight", ".", "--log", "logs", *mapped)["observed"]
        self.assertEqual((observed["metrics"], observed["ranks"]), (6, [0, 1]))
        self.assertEqual(cli("training-rank-skew", "logs", *mapped[:-2], "--ranks", "0,1")
                         ["timing"]["complete"], [1, 2, 3])
        for rank in (0, 1):
            paired = cli("training-run-compare", "logs", "logs", "--rank-a", rank, "--rank-b", rank, *right)
            self.assertEqual(paired["window"]["common"], [1, 2, 3])
            self.assertAlmostEqual(paired["median_time_change_pct"], 0, delta=0.002)
            self.assertEqual(paired["a"]["loss"], paired["b"]["loss"])
        for directory in ("logs", "traces"):
            timing = cli("training-rank-skew", directory)["timing"]
            self.assertEqual(timing["complete"], [1, 2, 3])
        custom = cli("training-rank-skew", "traces", "--step-prefix", "update/", "--ranks", "0,1")
        self.assertEqual(custom["timing"]["complete"], [1, 2, 3])
        for rank in (0, 1):
            source = f"traces/rank{rank}.pt.trace.json"
            windows = cli("training-step-analysis", source, "--step", 2)["windows"]
            self.assertGreater(windows[0]["host_next_us"], 0)
            labels = cli("training-step-analysis", source, "--inspect")["annotations"]
            self.assertIn("fetch_from_queue", {v["name"] for v in labels})
            local = cli("training-step-analysis", source, "--step-prefix", "update/", "--step", 2,
                        "--input-marker", "fetch_from_queue")["windows"][0]
            self.assertEqual(local["step"], 2)
            self.assertGreaterEqual(local["host_next_us"], windows[0]["host_next_us"])
            self.assertLessEqual(local["window_us"], windows[0]["window_us"])
            trace_cli = ROOT / "skills/fsdp2-profiling-analysis/scripts/trace_markers.py"
            for bounds, expected in [(("--step", 2), windows[0]),
                                     (("--start-us", local["start_us"], "--end-us", local["end_us"]), local)]:
                with self.subTest(rank=rank, bounds=bounds):
                    proc = subprocess.run([sys.executable, "-B", str(trace_cli), source, *map(str, bounds)],
                                          cwd=root, text=True, capture_output=True)
                    self.assertEqual(proc.returncode, 0, proc.stderr)
                    fsdp = json.loads(proc.stdout)
                    markers = fsdp["fsdp2"]["host_markers"]
                    self.assertTrue(any(item["marker"] == "all_gather" for item in markers), markers)
                    self.assertNotIn("metrics", fsdp)
                    self.assertNotIn("events", fsdp["fsdp2"])
                    self.assertAlmostEqual(fsdp["window"]["duration_s"] * 1e6, expected["window_us"], delta=0.01)
        self.assertGreaterEqual(len(list((root / "saved").glob("*.distcp"))), 2)
        state = cli("training-resume-check", "saved", "saved")["boundary"]
        self.assertEqual(state["a"]["step"], 3)
        self.assertIn("model", state["matches"])
