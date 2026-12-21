"""Read NVIDIA's pinned sixteen-rank test dumps without importing third-party code."""
import json
from pathlib import Path
import subprocess
import sys
import unittest

root = Path(__file__).resolve().parents[1]
folder = Path(sys.argv[1]).resolve()
p = subprocess.run([sys.executable, "-B", str(root / "scripts/toolbox.py"), "run", "training-failure-triage",
                    "--flight", str(folder), "--json"], cwd=root, text=True, capture_output=True)
if p.returncode:
    raise SystemExit(p.stderr or "No report")
report = json.loads(p.stdout)["flight"]
test = unittest.TestCase()
groups = report["groups"]
print("Flight Recorder:", report["summary"], "unreadable groups:", len(report["rejected"]))
test.assertGreater(len(groups), 1)
test.assertEqual(groups["0"]["members"], list(range(16)))
test.assertEqual(len(groups["0"]["sources"]), 16)
test.assertFalse(groups["0"]["missing_ranks"])
test.assertTrue(any(item["ignored_p2p"] for item in groups.values()))
test.assertTrue(any(item["checked"] or item["incomplete"] for item in groups.values()))
test.assertFalse(report["rejected"], report["rejected"])
test.assertTrue(report["pending_groups"])
test.assertTrue(any(state["completion_behind"] for item in groups.values() for state in item["progress"].values()))
