import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/launch.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import launch as target


class LaunchAuditTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-preflight/launch/v1")
        return data

    def test_nested(self):
        r = self.invoke(EXAMPLE / "launch.sbatch")
        self.assertEqual(r["estimated_workers"], 128)
        self.assertEqual(r["devices"], 16)
        self.assertTrue(r["issues"])

    def test_dynamic_and_late(self):
        path = self.tmp / "job"
        path.write_text("#SBATCH -N2\n#SBATCH --ntasks-per-node=1\nsrun torchrun --nnodes 2 --nproc_per_node 8 main.py")
        r = self.invoke(path, "--devices-per-node", 8)
        self.assertFalse(r["issues"])
        self.assertEqual(r["estimated_workers"], 16)
        path.write_text("echo x\n#SBATCH -N2\ntorchrun --nnodes 1 --nproc-per-node=$COUNT main.py")
        r = self.invoke(path)
        self.assertTrue(r["issues"])
        self.assertIsNone(r["estimated_workers"])

    def test_application_options_dont_override_launcher(self):
        p = self.tmp / "job"
        p.write_text("#SBATCH -N1\n#SBATCH --gpus-per-node=8\n"
                     "torchrun --standalone --nnodes=1 --nproc_per_node 8 train.py --nproc-per-node=64 --nnodes=2\n")
        r = self.invoke(p)
        self.assertEqual(r["estimated_workers"], 8)
        self.assertFalse(r["issues"])
        p.write_text("torchrun --nproc-per-node=8 run.py && touch sentinel\n")
        self.assertIsNone(self.invoke(p)["estimated_workers"])
        self.assertFalse((self.tmp / "sentinel").exists())
