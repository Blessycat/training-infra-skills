"""Regression coverage for the identical reader shipped with standalone skills."""
import gzip
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import native_logs as logs


class Logs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_megatron(self):
        log = self.root / "slurm-184.out"
        log.write_text("[rank3]: iteration      32/  500 | consumed samples: 4096 | "
                       "elapsed time per iteration (ms): 1,234.5 | learning rate: 1.2E-04 | "
                       "global batch size: 128 | lm loss: 2.11E+00 | grad norm: 0.432 | "
                       "loss scale: 4.0 | number of skipped iterations: 0 | number of nan iterations: 0\n")
        row, = logs.one(self.root)
        self.assertEqual((row["rank"], row["step"]), (3, 32))
        self.assertAlmostEqual(row["step_s"], 1.2345)
        self.assertEqual((row["samples"], row["consumed_samples"]), (128, 4096))
        self.assertEqual((row["loss"], row["grad_norm"], row["lr"]), (2.11, 0.432, 0.00012))
        self.assertEqual((row["loss_scale"], row["skipped"]), (4, 0))

    def test_torchtitan_gzip(self):
        with gzip.open(self.root / "rank_2.log.gz", "wt") as f:
            f.write("[titan] 2025-03-05 01:02:03,160 INFO \x1b[31mstep:  4  \x1b[32mloss: 2.01234  "
                    "grad_norm:  0.8910  memory: 12.30GiB(33.33%)  tps: 19,343  tflops: 1,200.03  mfu: 30.30%\x1b[0m\n")
        row, = logs.one(self.root)
        self.assertEqual((row["tps"], row["memory_gib"], row["rank"], row["step"]), (19343, 12.3, 2, 4))
        self.assertNotIn("step_s", row)
        self.assertNotIn("tokens", row)

    def test_real_hf_and_tensorboard_style(self):
        state = self.root / "trainer_state.json"
        state.write_text(json.dumps({"global_step": 100, "log_history": [
            {"step": 10, "learning_rate": 0.002, "loss": 2.3}, {"step": 10, "eval_loss": 1.1}]}))
        row, = logs.one(self.root)
        self.assertEqual((row["step"], row["lr"], row["history_index"]), (10, 0.002, 0))
        log = self.root / "log.jsonl"
        log.write_text('{"global_step": 5, "loss_metrics/global_avg_loss": 3, "time_metrics/end_to_end(s)": 0.4}\n')
        self.assertEqual(logs.one(log)[0]["step_s"], 0.4)
        with self.assertRaises(ValueError):
            logs.one(self.root)

    def test_local_is_not_global(self):
        path = self.root / "attempt_3/1"
        path.mkdir(parents=True)
        log = path / "stdout.log"
        log.write_text("[default1]: local_rank=1 step=1 loss=NaN step_time=17ms\n")
        row, = logs.one(self.root)
        self.assertEqual((row["attempt"], row["rank"], row["local_rank"]), (3, None, 1))
        self.assertEqual((row["loss"], row["step_s"]), ("nan", 0.017))
        log.write_text("step=3 loss=0\nstep=3 loss=2\n")
        with self.assertRaises(ValueError):
            logs.one(log)

    def test_interleaved_attempt_and_aux_loss(self):
        log = self.root / "merged.log"
        log.write_text("[rank0] attempt=0 step=8 lm loss: 2.0 | load balancing loss: 0.002\n"
                       "[rank0] attempt=1 step=8 lm loss: 2.1 | z loss: 0.01\n")
        with self.assertRaises(ValueError):
            logs.one(log)
        self.assertEqual(logs.one(log, attempt=1)[0]["loss"], 2.1)
        self.assertEqual(logs.one(log, attempt=0)[0]["loss"], 2.0)
