"""Exercise real CPU training outputs. All artifacts live in a disposable directory."""
from pathlib import Path
import sys
import json
import subprocess

from safetensors.torch import save_file
import tempfile
import unittest

import torch
from torch.profiler import profile, ProfilerActivity, record_function

ROOT = Path(__file__).resolve().parents[1]
SKILLS = ROOT / "skills"
sys.path.insert(0, str(SKILLS / "fsdp2-profiling-analysis/scripts/fsdp_profile"))
from trace_stream import Reader
sys.path.insert(0, str(SKILLS / "training-numerics-debug/scripts"))
from capture import capture
sys.path.insert(0, str(SKILLS / 'training-resume-check/scripts'))
from capture_step import record_step
sys.path.insert(0, str(SKILLS / 'training-rank-skew/scripts'))
from capture_router import routing_log


class TorchOutputs(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(124)
        tmp = tempfile.TemporaryDirectory(prefix="torch test ")
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 1))
        self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.data = torch.randn(8, 4)

    def update(self, batch):
        self.opt.zero_grad(set_to_none=True)
        loss = self.model(batch).square().mean()
        loss.backward()
        self.opt.step()
        return loss.detach().item()

    def cli(self, name, *args, code=0):
        path = ROOT / "scripts/toolbox.py"
        result = subprocess.run([sys.executable, "-B", str(path), "run", name, *map(str, args), "--json"],
                                capture_output=True, text=True, cwd=self.root)
        self.assertEqual(result.returncode, code, result.stderr + result.stdout)
        return json.loads(result.stdout)

    def test_safetensors(self):
        file = self.root / "model.safetensors"
        save_file(self.model.state_dict(), file, metadata={"format": "pt"})
        audit = self.cli("safetensors-checkpoint-audit", self.root)
        self.assertFalse(audit["issues"])
        self.assertEqual(audit["tensors"], len(self.model.state_dict()))
        self.assertEqual(audit["tensor_bytes"], sum(p.numel()*p.element_size() for p in self.model.parameters()))

    def test_native_profiler(self):
        trace = self.root / "worker.pt.trace.json"
        data = iter(torch.utils.data.DataLoader(self.data, batch_size=4))
        with profile(activities=[ProfilerActivity.CPU]) as prof:
            for step in range(2):
                with record_function(f"ProfilerStep#{step}"):
                    self.update(next(data))
        prof.export_chrome_trace(str(trace))
        with trace.open(encoding="utf-8") as source:
            names = {item.get("name", "") for item in Reader(source).events()}
        self.assertIn("ProfilerStep#1", names)
        self.assertTrue(any("DataLoader" in name for name in names))
        analysis = self.cli("training-step-analysis", self.root)
        self.assertEqual([r["step"] for r in analysis["windows"]], [0, 1])
        for row in analysis["windows"]:
            self.assertGreater(row["host_next_us"], 0)
            self.assertIsNone(row["device"])

    def test_diagnostics_from_native_gradients(self):
        logs = self.root / "rank_0.log"
        entries = []
        for step in range(1, 5):
            loss = self.update(self.data)
            norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            entries.append(f"step: {step} loss: {loss} grad_norm: {norm.item()}\n")
        bad = self.data.clone()
        bad[0, 0] = float("nan")
        entries.append(f"step: 5 loss: {self.update(bad)}\n")
        logs.write_text("".join(entries))
        data = self.cli("training-numerics-debug", logs)
        self.assertEqual(data["events"][0]["observed"]["step"], 5)
        self.assertEqual(data["events"][0]["previous"]["step"], 4)

    def test_pytorch_forward_backward_and_update(self):
        import copy

        old = copy.deepcopy(self.model.state_dict())
        paths = [self.root / f"trial{i}.jsonl" for i in range(4)]
        for i, path in enumerate(paths):
            self.model.load_state_dict(old)
            self.opt = torch.optim.AdamW(self.model.parameters(), lr=0.02 if i == 1 else 0.01)
            batch = self.data + 1 if i == 2 else self.data
            with capture(self.model, batch, path, modules=["0", "2"], step=7, max_values=6):
                self.update(batch)
            self.assertFalse(self.model[0]._forward_hooks)
        rows = [json.loads(line) for line in paths[0].read_text().splitlines()]
        self.assertEqual({r["phase"] for r in rows}, {"forward", "backward", "update"})
        self.assertLessEqual(max(len(r["values"]) for r in rows), 6)

        def compare(i):
            return self.cli("training-numerics-debug", paths[0], "--compare", paths[i],
                            "--tensors", "--atol", 0, "--rtol", 0)["first_issue"]

        self.assertEqual(compare(1)["key"][4], "update")
        self.assertEqual(compare(2)["kind"], "alignment")
        self.assertIsNone(compare(3))
        with self.assertRaises(FileExistsError):
            with capture(self.model, batch, paths[0], modules=["2"], step=1):
                pass
        with self.assertRaisesRegex(RuntimeError, "interrupted"):
            with capture(self.model, batch, self.root / "interrupted.jsonl", modules=["0"], step=1):
                raise RuntimeError("interrupted")
        self.assertFalse(self.model[0]._forward_hooks)
        self.assertFalse((self.root / "interrupted.jsonl").exists())

    def state(self, step):
        return {"model": self.model.state_dict(), "optimizer": self.opt.state_dict(),
                "scheduler": {"last_epoch": step}, "rng_state": torch.random.get_rng_state(),
                "cursor": {"position": step * 8}, "world_size": 1, "step": step}

    def test_native_checkpoint_and_next_step(self):
        self.update(self.data)
        files = [self.root / f"stage{i}.pt" for i in range(4)]
        torch.save(self.state(1), files[0])
        restored = torch.load(files[0], map_location="cpu", weights_only=True)
        self.update(self.data)
        torch.save(self.state(2), files[2])
        self.model.load_state_dict(restored["model"])
        self.opt.load_state_dict(restored["optimizer"])
        torch.random.set_rng_state(restored["rng_state"])
        torch.save(self.state(1), files[1])
        self.update(self.data)
        torch.save(self.state(2), files[3])
        args = [*files[:2], "--after-a", files[2], "--after-b", files[3]]
        data = self.cli("training-resume-check", *args)
        self.assertEqual(data["status"], "recorded_state_match", data)
        self.assertIn("optimizer", data["after"]["matches"])
        state = torch.load(files[1], weights_only=True)
        state["model_state_dict"] = state.pop("model")
        state["optimizer_state_dict"] = state.pop("optimizer")
        torch.save(state, files[1])
        alias = self.cli("training-resume-check", *files[:2])
        self.assertEqual(alias["status"], "recorded_state_match")
        self.opt.param_groups[0]["lr"] = 0.5
        torch.save(self.state(2), files[3])
        result = self.cli("training-resume-check", *args)
        self.assertEqual(result["status"], "different")
        self.assertEqual(result["after"]["differences"][0]["section"], "optimizer")
        self.assertFalse(result["boundary"]["differences"])

    def test_resume_probe(self):
        import copy
        self.update(self.data)
        start = copy.deepcopy(self.state(1))
        paths = [self.root / f"record{i}.json" for i in range(3)]
        for i, path in enumerate(paths):
            state = copy.deepcopy(start)
            self.model.load_state_dict(state["model"])
            self.opt.load_state_dict(state["optimizer"])
            torch.random.set_rng_state(state["rng_state"])
            batch = self.data if i < 2 else self.data.flip(0)
            with record_step(path, self.model, self.opt, batch, boundary=1, resumed=i > 0, cursor=state["cursor"]):
                self.update(batch)
        same = self.cli("training-resume-check", *paths[:2])
        self.assertEqual(same["update"], "match")
        other = self.cli("training-resume-check", paths[0], paths[2])
        self.assertIn("sample_digest", other["differences"])
        with self.assertRaisesRegex(ValueError, "optimizer.step"):
            with record_step(self.root / "skipped.json", self.model, self.opt, self.data, boundary=1):
                pass

    def test_native_distributed_checkpoint(self):
        import torch.distributed.checkpoint as dcp

        self.update(self.data)
        a, b = self.root / "dcp_a", self.root / "dcp_b"
        dcp.save(self.state(1), checkpoint_id=a, no_dist=True)
        with torch.no_grad():
            self.model[0].bias.add_(0.125)
        dcp.save(self.state(1), checkpoint_id=b, no_dist=True)
        result = self.cli("training-resume-check", a, b)
        self.assertEqual(result["status"], "different", result)
        self.assertEqual(result["boundary"]["a"]["step"], 1)
        self.assertEqual(result["boundary"]["differences"][0]["section"], "model")
        self.assertIn("bias", result["boundary"]["differences"][0]["keys"][0])
        shard = next(b.glob("*.distcp"))
        shard.write_bytes(shard.read_bytes()[:10])
        p = subprocess.run([sys.executable, "-B", str(ROOT / "scripts/toolbox.py"), "run",
                            "training-resume-check", str(a), str(b)], text=True, capture_output=True)
        self.assertEqual(p.returncode, 2)
        self.assertIn("Truncated", p.stderr)
        self.assertNotIn("Traceback", p.stderr)

    def test_trainer_checkpoint(self):
        self.update(self.data)
        for name in ("reference", "resumed"):
            target = self.root / name
            target.mkdir()
            (target / "trainer_state.json").write_text('{"global_step": 1,"log_history":[]}')
            torch.save(self.opt.state_dict(), target / "optimizer.pt")
            save_file(self.model.state_dict(), target / "model.safetensors")
        report = self.cli("training-resume-check", self.root / "reference", self.root / "resumed")
        self.assertEqual(report["status"], "partial")
        self.assertIn("model", report["boundary"]["matches"])
        self.assertIn("optimizer", report["boundary"]["matches"])
        self.assertIn("rng", [m["section"] for m in report["boundary"]["missing"]])

    def test_router_counts_from_topk(self):
        target = self.root / "router.csv"
        scores = torch.randn(16, 6)
        ids = torch.topk(scores, 2, dim=1).indices
        keep = torch.ones_like(ids, dtype=torch.bool)
        keep[:2] = False
        with routing_log(target, owners=[0, 0, 1, 1, 2, 2]) as emit:
            emit(ids, step=1, group="ep0", layer=3, accepted=keep)
            emit(ids, step=2, group="ep0", layer=3)
        report = self.cli("training-rank-skew", "--expert-log", target, "--tokens", 16, "--top-k", 2)
        known, unknown = report["experts"]["groups"]
        self.assertEqual(known["dropped"], 4)
        self.assertEqual(sum(known["accepted_by_rank"]), 28)
        self.assertEqual(sum(unknown["routed_by_rank"]), 32)
        self.assertIsNone(unknown["accepted_by_rank"])
        self.assertIsNone(unknown["drop_fraction"])

    def test_yaml_training_arguments(self):
        p = self.root / "training.yaml"
        p.write_text("per_device_train_batch_size: 2\ngradient_accumulation_steps: 4\n")
        result = self.cli("training-preflight", p, "--world-size", 8, "--data-replicas", 4)
        self.assertEqual(result["recipe"]["batch"]["global_samples"], 32)
