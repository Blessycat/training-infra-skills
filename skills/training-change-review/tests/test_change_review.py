import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/review.py"
EXAMPLE = ROOT / "examples"
sys.path.insert(0, str(ROOT / "scripts"))
import review as target


class ChangeReviewTests(unittest.TestCase):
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
        self.assertEqual(data["schema"], "training-change-review/v1")
        return data

    def test_old_evidence(self):
        r = self.invoke(EXAMPLE / "change.diff", "--revision", "demo-v2", "--claim-speed",
                        "--evidence", EXAMPLE / "evidence.json")
        self.assertIn("device_path", r["missing"])
        self.assertIn("backward", r["required"])
        self.assertNotIn("unit", r["missing"])
        self.assertIn("controlled_run", r["required"])

    def test_checkpoint_and_docs(self):
        p = self.tmp / "p"
        change = "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-checkpoint()\n+save()\n"
        p.write_text(change)
        self.assertIn("resume_next_update", self.invoke(p)["missing"])
        p.write_text(change.replace("a.py", "a.md"))
        self.assertFalse(self.invoke(p)["required"])
        p.write_text(change.replace("a.py", "a.md") + change)
        self.assertEqual(self.invoke(p)["files"], ["a.md", "a.py"])
        p.write_text(change.split("+save()")[0])
        self.invoke(p, code=2)

    def test_incomplete_hunk_cannot_be_hidden_by_next_file(self):
        p = self.tmp / "bad.diff"
        p.write_text("--- a/data.py\n+++ b/data.py\n@@ -1 +1 @@\n-removed()\n" +
                     (EXAMPLE / "change.diff").read_text())
        self.invoke(p, code=2)

    def test_failure_outweighs_success_in_same_revision(self):
        p = self.tmp / "evidence.json"
        p.write_text(json.dumps([dict(check="unit", revision="demo", status=status, source="run")
                                 for status in ("pass", "fail")]))
        result = self.invoke(EXAMPLE / "change.diff", "--evidence", p, "--revision", "demo")
        self.assertIn("unit", result["failed"])
