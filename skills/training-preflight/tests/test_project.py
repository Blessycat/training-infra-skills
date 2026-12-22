import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

SKILL = Path(__file__).resolve().parents[1]


class ProjectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.script = self.root / "train.sh"
        self.script.write_text("#SBATCH -N1\n#SBATCH --gres=gpu:a100:8\nN=8\n"
                               "python -m torch.distributed.run --standalone --nproc-per-node=$N "
                               "train.py --config run.json\n")
        (self.root / "train.py").write_text('raise RuntimeError("must never run")\n')
        sample = (SKILL / "examples/slots.json").read_text()
        for name in ("other.json", "run.json"):
            (self.root / name).write_text(sample)
        self.log = self.root / "slurm-55.out"
        self.log.write_text("[rank0] 2026-04-25T13:00:15Z world_size=8 step: 10 loss: 2 tps: 1,300\n")

    def cli(self, *args, code=0):
        p = subprocess.run([sys.executable, "-B", str(SKILL / "scripts/project.py"), str(self.root),
                            *map(str, args), "--json"], text=True, capture_output=True, cwd=self.root)
        self.assertEqual(p.returncode, code, p.stderr + p.stdout)
        self.assertNotIn("Traceback", p.stderr)
        return json.loads(p.stdout) if code != 2 else p.stderr

    def test_pipeline(self):
        t = self.root / "jobs.txt"
        t.write_text("JobIDRaw|Submit|Eligible|Start|End\n"
                     "55|2026-04-25T12:58:00Z|2026-04-25T12:59:00Z|2026-04-25T13:00:00Z|Unknown\n")
        result = self.cli("--log", self.log, "--job", 55, "--accounting", t, "--clocks-aligned",
                          "--framework", "torchtitan")
        self.assertTrue(result["config"].endswith("run.json"))
        self.assertEqual(result["launch"]["devices"], 8)
        self.assertEqual(result["recipe"]["mesh"]["dp"], 2)
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["startup"]["queue_s"], 60)
        self.assertFalse(result["startup"]["reached_update"])
        self.assertEqual(result["observed"]["streams"][0]["start_to_first_metric_s"], 15)

    def test_mismatch(self):
        result = self.cli("--log", self.log, "--world-size", 16, code=1)
        self.assertEqual(result["world_sources"], {"--world-size": 16, "launcher": 8, "log": 8})
        self.assertTrue(result["blockers"])

    def test_ambiguity_no_execution(self):
        (self.root / "second.sh").write_text("torchrun --nproc-per-node=1 run.py; touch BAD\n")
        self.assertIn("--script", self.cli(code=2))
        self.assertFalse((self.root / "BAD").exists())

    def test_deepspeed(self):
        cfg = self.root / "run.json"
        cfg.write_text('{"train_micro_batch_size_per_gpu":2,"gradient_accumulation_steps":2,"train_batch_size":16}')
        result = self.cli("--data-replicas", 8, code=1)
        self.assertEqual(result["recipe"]["batch"]["global_samples"], 32)
        self.assertTrue(result["blockers"])

    def test_python_recipe_never_executes(self):
        file = self.root / "recipes.py"
        file.write_text("from pathlib import Path\nPath('BAD').touch()\n"
                        "def probe():\n"
                        "    layout = ParallelismConfig(data_parallel_replicate_degree=1, data_parallel_shard_degree=-1,"
                        " tensor_parallel_degree=2, context_parallel_degree=1, pipeline_parallel_degree=1,"
                        " expert_parallel_degree=1)\n"
                        "    return Trainer.Config(training=TrainingConfig(local_batch_size=2, global_batch_size=16,"
                        " seq_len=512), parallelism=layout)\n")
        self.script.write_text('N=$' + '{N:-4}\nFLAG=x torchrun --nproc-per-node=$N -m torchtitan.train '
                               '--module recipes --config probe\n')
        result = self.cli("--recipe-module", "recipes", "--recipe-name", "probe")
        self.assertFalse((self.root / "BAD").exists())
        self.assertEqual(result["recipe"]["mesh"]["dp"], 2)
        self.assertEqual(result["recipe"]["batch"]["accumulation"], 4)
        self.assertEqual(result["status"], "unverified")
