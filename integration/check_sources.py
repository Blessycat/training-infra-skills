"""Verify navigation of pinned public training code without importing it or executing a job."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

root = Path(__file__).resolve().parents[1]
test = unittest.TestCase()
for name, path, expected in (
    ("nanoGPT", "upstream-nanogpt/train.py", {"distributed", "state", "data", "update", "report"}),
    ("ImageNet", "upstream-examples/imagenet/main.py", {"entry", "config", "distributed", "data", "state", "update"}),
    ("Accelerate", "upstream-accelerate/examples/nlp_example.py", {"entry", "config", "distributed", "update"}),
):
    file = root / path
    command = [sys.executable, "-IB", str(root / "scripts/toolbox.py"), "run",
               "training-preflight", str(file), "--json"]
    proc = subprocess.run(command, cwd=root, capture_output=True, text=True, check=True)
    item = json.loads(proc.stdout)
    test.assertEqual(item["adapter"], "generic")
    test.assertEqual(item["status"], "unverified")
    test.assertNotIn("recipe", item)
    test.assertFalse(item["world_sources"])
    test.assertFalse(item["blockers"])
    sites = item["source_review"]["sites"]
    kinds = {s["kind"] for s in sites}
    test.assertTrue(expected.issubset(kinds), (name, expected - kinds))
    lines = file.read_text(encoding="utf-8").splitlines()
    steps = [s["line"] for s in sites if s["kind"] == "update" and s["symbol"].endswith(".step")]
    expected_steps = {"nanoGPT": [311], "ImageNet": [348], "Accelerate": [168]}
    test.assertEqual(steps, expected_steps[name])
    if name != "nanoGPT":
        test.assertTrue(any(s["kind"] == "schedule" for s in sites))
    for n in steps:
        test.assertIn(".step(", lines[n - 1])
    print(f"{name}: generic, {len(sites)} source sites, step calls on lines {steps}, runtime unverified")
