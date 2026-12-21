import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "examples"))
from preflight import inspect, parse
from demo import CONFIG, fake_evidence

RAW = CONFIG.read_bytes()


def tokens():
    return json.loads(RAW)


def samples():
    doc = tokens()
    doc["training"] = {"local_batch_size": 4, "global_batch_size": 32, "seq_len": 100}
    doc["parallelism"].update(expert_parallel_degree=1)
    return doc


def check(doc, world=8):
    return inspect(json.dumps(doc).encode(), world)


def fields(result, key="blockers"):
    return {x["field"] for x in result[key]}


class Recipe(unittest.TestCase):
    def test_only_config_is_not_success(self):
        r = inspect(RAW, 8)
        self.assertEqual(r["status"], "unverified")
        self.assertIn("short_run", fields(r, "unverified"))
        self.assertEqual(r["config_sha256"], hashlib.sha256(RAW).hexdigest())
        self.assertEqual(r["mesh"]["dp"], 2)
        self.assertEqual(r["mesh"]["shard"], 2)
        self.assertEqual(r["batch"]["global_slots"], 16384)
        self.assertEqual(r["batch"]["accumulation"], 2)
        self.assertNotIn("supervision", r)

    def test_mesh_conflicts(self):
        doc = tokens()
        self.assertEqual(check(doc, world=7)["status"], "blocked")
        doc["parallelism"]["data_parallel_shard_degree"] = 1
        self.assertIn("parallelism.data_parallel_shard_degree", fields(check(doc)))

    def test_ep_reuses_ranks(self):
        doc = tokens()
        doc["parallelism"]["expert_parallel_degree"] = 8
        self.assertEqual(check(doc)["blockers"], [])
        doc["parallelism"]["expert_parallel_degree"] = 3
        self.assertIn("parallelism.expert_parallel_degree", fields(check(doc)))

    def test_legacy_etp(self):
        doc = samples()
        p = doc["parallelism"]
        p.update(expert_parallel_degree=2, expert_tensor_parallel_degree=1)
        self.assertIn("parallelism.expert_parallel_degree", fields(check(doc)))
        p["expert_tensor_parallel_degree"] = 2
        self.assertEqual(check(doc)["blockers"], [])
        del p["expert_tensor_parallel_degree"]
        self.assertIn("parallelism.expert_tensor_parallel_degree", fields(check(doc), "unverified"))

    def test_token_budget_is_not_data_parallel_times_tp(self):
        doc = tokens()
        doc["training"]["num_tokens_per_train_step"] = -1
        doc["parallelism"]["num_pp_microbatches"] = 16
        self.assertEqual(check(doc)["batch"]["global_slots"], 8192)
        doc["parallelism"].update(pipeline_parallel_degree=2, num_pp_microbatches=3)
        self.assertEqual(check(doc)["batch"]["global_slots"], 12288)
        doc["training"]["num_tokens_per_train_step"] = 12000
        self.assertIn("training.num_tokens_per_train_step", fields(check(doc)))

    def test_activation_partition(self):
        doc = tokens()
        doc["training"].update(num_tokens_per_microbatch_per_dp_rank=4098, num_tokens_per_train_step=-1)
        self.assertIn("training.num_tokens_per_microbatch_per_dp_rank", fields(check(doc)))
        doc["parallelism"]["enable_sequence_parallel"] = False
        self.assertFalse(check(doc)["blockers"])

    def test_legacy_samples(self):
        doc = samples()
        result = check(doc)
        self.assertEqual(result["batch"]["nominal_slots"], 3200)
        self.assertEqual(result["batch"]["accumulation"], 4)
        doc["training"]["global_batch_size"] = -1
        self.assertEqual(check(doc)["batch"]["global_samples"], 8)
        doc["training"]["global_batch_size"] = 11
        self.assertIn("training.global_batch_size", fields(check(doc)))

    def test_pp_local_split(self):
        doc = samples()
        doc["parallelism"].update(pipeline_parallel_degree=2, pipeline_parallel_microbatch_size=3)
        self.assertIn("parallelism.pipeline_parallel_microbatch_size", fields(check(doc)))

    def test_no_implicit_defaults(self):
        doc = tokens()
        del doc["parallelism"]["tensor_parallel_degree"]
        r = check(doc)
        self.assertNotIn("mesh", r)
        self.assertIn("parallelism.tensor_parallel_degree", fields(r, "unverified"))
        self.assertNotIn("accumulation", r["batch"])

    def test_skip_unknown_schema(self):
        r = check({})
        self.assertIn("training", fields(r, "unverified"))
        self.assertNotIn("mesh", r)
        doc = tokens()
        doc["training"]["local_batch_size"] = 2
        with self.assertRaisesRegex(ValueError, "共存"):
            check(doc)

    def test_flags(self):
        doc = samples()
        doc["training"]["debug_moe_force_load_balance"] = True
        doc.update(checkpoint={"enable": False}, comm={"backend": "real_pp_fake_spmd"},
                   profiling={"enable_profiling": True})
        r = check(doc)
        self.assertEqual(fields(r), {"training.debug_moe_force_load_balance", "checkpoint.enable", "comm.backend"})
        self.assertIn("profiling.enable_profiling", fields(r, "notes"))

    def test_text_booleans_cannot_pass(self):
        for key, value in [("checkpoint", {"enable": "false"}), ("comm", {"backend": 1}),
                           ("profiling", {"enable_profiling": "no"})]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                check({**samples(), key: value})

    def test_bad_values(self):
        for v in (False, 0, 1.5, "2", -1):
            doc = tokens()
            doc["parallelism"]["tensor_parallel_degree"] = v
            with self.assertRaises(ValueError):
                check(doc)
        for value in [b'{"x":1,"x":2}', b'[]', b'{"x":NaN}']:
            with self.assertRaises(ValueError):
                parse(value)

    @unittest.skipUnless(sys.version_info >= (3, 11), "TOML requires Python 3.11")
    def test_native_toml(self):
        report = inspect((ROOT / "examples/samples.toml").read_bytes(), 8, toml=True)
        self.assertEqual(report["batch"]["accumulation"], 4)
        self.assertEqual(report["mesh"]["dp"], 4)


class ShortRun(unittest.TestCase):
    def test_record(self):
        report = inspect(RAW, 8, fake_evidence())
        self.assertEqual(report["status"], "checks_passed")
        self.assertEqual(report["supervision"]["total"], 2380)
        self.assertNotEqual(report["supervision"]["total"], report["batch"]["global_slots"])

    def test_zero_mask_is_blocking(self):
        proof = fake_evidence()
        proof["supervised_tokens_by_dp"] = [1200, 0]
        report = inspect(RAW, 8, proof)
        self.assertEqual(report["status"], "blocked")
        self.assertEqual(report["supervision"]["empty_dp"], [1])
        proof["supervised_tokens_by_dp"] = [200] * 8
        self.assertIn("supervised_tokens_by_dp", fields(inspect(RAW, 8, proof)))

    def test_missing_and_false_are_different(self):
        proof = fake_evidence()
        del proof["finite"]
        self.assertEqual(inspect(RAW, 8, proof)["status"], "unverified")
        proof.update(path_verified=False, parameters_updated=False, updates=0)
        self.assertEqual(fields(inspect(RAW, 8, proof)), {"path_verified", "parameters_updated", "updates"})

    def test_mismatched_config_or_world(self):
        with self.assertRaises(ValueError):
            inspect(RAW + b" ", 8, fake_evidence())
        with self.assertRaises(ValueError):
            inspect(RAW, 16, fake_evidence())
        doc = tokens()
        doc["world_size"] = 4
        with self.assertRaises(ValueError):
            check(doc, 8)

    def test_ranks_budget_and_type(self):
        proof = fake_evidence()
        proof.update(observed_ranks=[0] * 8, peak_gib=56)
        self.assertEqual(fields(inspect(RAW, 8, proof)), {"observed_ranks", "peak_gib"})
        for k, v in (("path_verified", 1), ("updates", True), ("peak_gib", float("nan")),
                     ("extra", 3), ("supervised_tokens_by_dp", [0, -1])):
            with self.subTest(k=k), self.assertRaises(ValueError):
                inspect(RAW, 8, {**fake_evidence(), k: v})

    def test_cli_exit_codes(self):
        exe = [sys.executable, "-B", str(ROOT / "scripts/preflight.py"), str(CONFIG), "--world-size", "8", "--json"]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "evidence.json"
            for update, code in [(None, 3), ({}, 0), ({"finite": False}, 1), ({"config_sha256": "no"}, 2)]:
                args = exe.copy()
                if update is not None:
                    path.write_text(json.dumps({**fake_evidence(), **update}), encoding="utf-8")
                    args += ["--evidence", str(path)]
                proc = subprocess.run(args, text=True, capture_output=True)
                self.assertEqual(proc.returncode, code, proc.stderr)
                if code == 2:
                    self.assertFalse(proc.stdout)
                    self.assertNotIn("Traceback", proc.stderr)
                else:
                    self.assertEqual(json.loads(proc.stdout)["world_size"], 8)

    def test_demo(self):
        proc = subprocess.run([sys.executable, "-B", str(ROOT / "examples/demo.py")],
                              capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("独立 DP 分片 [1]", proc.stdout)


class FixedBatch(unittest.TestCase):
    def call(self, *params, code=3):
        cmd = [sys.executable, "-B", str(ROOT / "scripts/preflight.py"),
               "--world-size", "12", "--json", *map(str, params)]
        r = subprocess.run(cmd, text=True, capture_output=True)
        self.assertEqual(r.returncode, code, r.stderr)
        self.assertNotIn("Traceback", r.stderr)
        return json.loads(r.stdout) if r.stdout else {}

    def test_only_independent_replicas_multiply_the_batch(self):
        args = ("--data-replicas", 3, "--micro-batch-size", 5, "--accumulation-steps", 4)
        r = self.call(*args)
        self.assertEqual(r["batch"]["global_samples"], 60)
        self.assertIsNone(r["config_sha256"])
        self.assertNotIn("mesh", r)
        self.assertEqual(r["status"], "unverified")
        self.assertEqual(fields(self.call(*args, "--global-batch-size", 240, code=1)), {"global_batch_size"})

    def test_no_guessed_replicas_or_mixed_units(self):
        r = self.call("--micro-batch-size", 8, "--accumulation-steps", 1)
        self.assertNotIn("global_samples", r["batch"])
        self.assertIn("data_replicas", fields(r, "unverified"))
        self.assertEqual(fields(self.call("--data-replicas", 5, code=1)), {"data_replicas"})
        self.call("--data-replicas", 0, code=2)
        self.call("--data-replicas", 2, CONFIG, code=2)
        self.call("--micro-batch-size", 1, "--evidence", "missing", code=2)


if __name__ == "__main__":
    unittest.main()
