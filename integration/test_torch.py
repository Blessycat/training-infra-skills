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
sys.path.insert(0, str(SKILLS / "fsdp2-profile-analysis/scripts/fsdp_profile"))
from trace_stream import Reader
sys.path.insert(0, str(SKILLS / "training-numerics-debug/scripts"))
from capture import capture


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
