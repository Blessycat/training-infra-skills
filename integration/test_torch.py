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
